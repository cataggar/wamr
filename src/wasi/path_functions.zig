//! Preview 1 functions that take a path.
//!
//! Every path is copied out of guest memory once and resolved below the
//! descriptor's directory by `beneath.zig`; nothing here hands a guest path to
//! the operating system. A path that leaves the directory, through `..`, an
//! absolute name or a symbolic link, fails with `perm`, as in Wasmtime.

const std = @import("std");
const builtin = @import("builtin");
const wasi_core = @import("wasi_core.zig");
const wasi = @import("wasi.zig");
const beneath = @import("beneath.zig");
const host = @import("host_functions.zig");

const Resolver = beneath.Resolver;

fn errno(e: wasi.Errno) i32 {
    return @intCast(@backingInt(e));
}

fn pathErr(err: anyerror) i32 {
    return switch (err) {
        error.Escape => errno(.perm),
        else => host.mapStdIoErr(err),
    };
}

/// Bounds-checks a guest path; the resolver copies it before reading it.
fn guestPath(mem: []u8, ptr: u32, len: u32) ?[]const u8 {
    if (@as(u64, ptr) + len > mem.len) return null;
    return mem[ptr..][0..len];
}

/// Copies the guest path at `ptr` into `r`.
fn initResolver(r: *Resolver, ctx: *wasi.WasiCtx, dir: std.Io.Dir, mem: []u8, ptr: u32, len: u32) ?i32 {
    const path = guestPath(mem, ptr, len) orelse return wasi_core.WASI_EINVAL;
    r.init(ctx.io, dir, path) catch |err| return pathErr(err);
    return null;
}

/// Whether `path` climbs above its start through `..` alone, which needs
/// no file system access to tell. Links are checked by the resolver.
fn pathEscapesLexically(path: []const u8) bool {
    var depth: i32 = 0;
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            depth -= 1;
            if (depth < 0) return true;
            continue;
        }
        depth += 1;
    }
    return false;
}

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
        return .{ .err = errno(.notdir) };
    }
    if (entry.host_dir == null) {
        lease.release();
        return .{ .err = wasi_core.WASI_EBADF };
    }
    return .{ .ok = lease };
}

fn publishDir(ctx: *wasi.WasiCtx, mem: []u8, dir: std.Io.Dir, fdflags: u32, base: u64, inh: u64, fd_ptr: u32) i32 {
    const new_fd = ctx.fd_table.create(.{
        .kind = .directory,
        .host_dir = dir,
        .fdflags = @intCast(fdflags & wasi.FDFLAGS_ALL),
        .rights_base = base & wasi.DIRECTORY_BASE_RIGHTS,
        .rights_inheriting = inh & wasi.DIRECTORY_INHERITING_RIGHTS,
    }) catch {
        var d = dir;
        d.close(ctx.io);
        return wasi_core.WASI_EINVAL;
    };
    if (!wasi_core.memWriteU32(mem, fd_ptr, new_fd)) {
        std.debug.assert(ctx.fd_table.remove(new_fd));
        return wasi_core.WASI_EINVAL;
    }
    return wasi_core.WASI_ESUCCESS;
}

/// `path_open` core: resolve `path` below the dirfd's host Dir, honor
/// preview1 oflags / dirflags / fdflags, persist requested rights onto the
/// new FdEntry, and write the new fd to `fd_ptr`.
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
    var r: Resolver = undefined;
    if (initResolver(&r, ctx, dir_entry.host_dir.?, mem, path_ptr, path_len)) |e| return e;
    defer r.deinit();

    // Absolute paths and paths that climb above the dirfd are refused
    // before the flags are checked; the resolver refuses links that leave.
    const path = r.path();
    if ((path.len > 0 and path[0] == '/') or pathEscapesLexically(path)) return errno(.perm);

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
            return errno(.notcapable);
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
            return errno(.isdir);
        }
    }

    if (want_dir) {
        const new_dir = beneath.openDir(&r, .{
            .iterate = true,
            .follow_symlinks = follow,
        }) catch |err| return pathErr(err);
        return publishDir(ctx, mem, new_dir, fdflags, base, inh, fd_ptr);
    }

    var file: std.Io.File = if (want_creat) blk: {
        break :blk beneath.createFile(&r, .{
            .read = can_read,
            .truncate = want_trunc,
            .exclusive = want_excl,
        }, follow) catch |err| return pathErr(err);
    } else blk: {
        const mode: std.Io.Dir.OpenFileOptions.Mode = if (can_read and can_write)
            .read_write
        else if (can_write)
            .write_only
        else
            .read_only;
        var f = beneath.openFile(&r, .{
            .mode = mode,
            .follow_symlinks = follow,
        }) catch |err| switch (err) {
            // Opening a path that turns out to be a directory without
            // OFLAGS_DIRECTORY is allowed in preview1: fall through to
            // openDir so the guest gets a directory fd.
            error.IsDir => {
                const nd = beneath.openDir(&r, .{
                    .iterate = true,
                    .follow_symlinks = follow,
                }) catch |err2| return pathErr(err2);
                return publishDir(ctx, mem, nd, fdflags, base, inh, fd_ptr);
            },
            else => return pathErr(err),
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
    var r: Resolver = undefined;
    if (initResolver(&r, ctx, dir_lease.snapshot().host_dir.?, mem, path_ptr, path_len)) |e| return e;
    defer r.deinit();
    const stat = beneath.statFile(&r, (lookup_flags & 0x1) != 0) catch |err| return pathErr(err);
    return host.writeFilestat(mem, buf_ptr, stat, host.filetypeFromIoKind(stat.kind));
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
    var r: Resolver = undefined;
    if (initResolver(&r, ctx, dir_lease.snapshot().host_dir.?, mem, path_ptr, path_len)) |e| return e;
    defer r.deinit();

    if (builtin.os.tag != .linux) return errno(.notsup);
    const linux = std.os.linux;

    const p = r.followedParent((lookup_flags & 0x1) != 0) catch |err| return pathErr(err);
    // utimensat takes a NUL-terminated C string; a component is short.
    var c_name: [std.Io.Dir.max_name_bytes + 1]u8 = undefined;
    if (p.name.len >= c_name.len) return errno(.nametoolong);
    @memcpy(c_name[0..p.name.len], p.name);
    c_name[p.name.len] = 0;

    var times: [2]linux.timespec = undefined;
    times[0] = host.nsToFutimens(atim, fst_flags, wasi.FSTFLAGS_ATIM, wasi.FSTFLAGS_ATIM_NOW);
    times[1] = host.nsToFutimens(mtim, fst_flags, wasi.FSTFLAGS_MTIM, wasi.FSTFLAGS_MTIM_NOW);

    // The resolver followed any link that should be; never follow here.
    const rc = linux.utimensat(@intCast(p.dir.handle), @ptrCast(&c_name), &times, linux.AT.SYMLINK_NOFOLLOW);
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
    var r: Resolver = undefined;
    if (initResolver(&r, ctx, dir_lease.snapshot().host_dir.?, mem, path_ptr, path_len)) |e| return e;
    defer r.deinit();
    beneath.createDir(&r, .default_dir) catch |err| return pathErr(err);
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
    var r: Resolver = undefined;
    if (initResolver(&r, ctx, dir_lease.snapshot().host_dir.?, mem, path_ptr, path_len)) |e| return e;
    defer r.deinit();
    beneath.deleteDir(&r) catch |err| return pathErr(err);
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
    var r: Resolver = undefined;
    if (initResolver(&r, ctx, dir_lease.snapshot().host_dir.?, mem, path_ptr, path_len)) |e| return e;
    defer r.deinit();
    beneath.deleteFile(&r) catch |err| return pathErr(err);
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
    var old: Resolver = undefined;
    if (initResolver(&old, ctx, old_dir_lease.snapshot().host_dir.?, mem, old_path_ptr, old_path_len)) |e| return e;
    defer old.deinit();
    var new: Resolver = undefined;
    if (initResolver(&new, ctx, new_dir_lease.snapshot().host_dir.?, mem, new_path_ptr, new_path_len)) |e| return e;
    defer new.deinit();
    beneath.hardLink(&old, &new, (old_flags & 0x1) != 0) catch |err| return pathErr(err);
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
    var old: Resolver = undefined;
    if (initResolver(&old, ctx, old_dir_lease.snapshot().host_dir.?, mem, old_path_ptr, old_path_len)) |e| return e;
    defer old.deinit();
    var new: Resolver = undefined;
    if (initResolver(&new, ctx, new_dir_lease.snapshot().host_dir.?, mem, new_path_ptr, new_path_len)) |e| return e;
    defer new.deinit();
    beneath.rename(&old, &new) catch |err| return pathErr(err);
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
    const guest_target = guestPath(mem, old_path_ptr, old_path_len) orelse
        return wasi_core.WASI_EINVAL;
    // The target is stored in the link, so check and store the same copy.
    var target_buf: [beneath.max_path_bytes]u8 = undefined;
    if (guest_target.len >= target_buf.len) return errno(.nametoolong);
    const target = target_buf[0..guest_target.len];
    @memcpy(target, guest_target);
    if (std.mem.indexOfScalar(u8, target, 0) != null) return wasi_core.WASI_EINVAL;
    // Absolute targets are refused, as in Wasmtime; relative ones, `..`
    // included, are stored as given and checked when a path follows them.
    if (target.len > 0 and target[0] == '/') return errno(.perm);
    var r: Resolver = undefined;
    if (initResolver(&r, ctx, dir_lease.snapshot().host_dir.?, mem, new_path_ptr, new_path_len)) |e| return e;
    defer r.deinit();
    beneath.symLink(&r, target) catch |err| return pathErr(err);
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
    var r: Resolver = undefined;
    if (initResolver(&r, ctx, dir_lease.snapshot().host_dir.?, mem, path_ptr, path_len)) |e| return e;
    defer r.deinit();
    if (@as(u64, buf_ptr) + buf_len > mem.len) return wasi_core.WASI_EINVAL;
    if (@as(u64, bufused_ptr) + 4 > mem.len) return wasi_core.WASI_EINVAL;
    // An empty buffer still resolves the path and reads the link, as in
    // Wasmtime, so that a path that leaves fails here too. Windows refuses a
    // buffer that is too small for the target.
    var scratch: [1024]u8 = undefined;
    const dest = if (buf_len == 0) scratch[0..] else mem[buf_ptr..][0..buf_len];
    const n = beneath.readLink(&r, dest) catch |err| return pathErr(err);
    const used: u32 = if (buf_len == 0) 0 else @intCast(n);
    if (!wasi_core.memWriteU32(mem, bufused_ptr, used)) return wasi_core.WASI_EINVAL;
    return wasi_core.WASI_ESUCCESS;
}

test {
    _ = @import("path_functions_test.zig");
}
