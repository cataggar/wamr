//! Path resolution that stays below a directory handle.
//!
//! WASI path functions turn (directory handle, relative path) into
//! (handle of the parent directory, last component) here and then act on
//! that pair alone, so the operating system never resolves a guest path by
//! its own rules: the walk below hands it one component at a time, and
//! `openat2` only ever gets a path together with `RESOLVE_BENEATH`.
//!
//! The walk opens each directory relative to the previous handle without
//! following links and keeps the handles, so `..` returns to the directory
//! the walk really came from and never goes above the start. A component that
//! is a symbolic link is read and its text is resolved by the same walk, up to
//! `max_links` links; an absolute target, or one that leads above the start,
//! is an `error.Escape`. In the walk the last component is never followed by
//! the operation itself: when following is wanted, the link is resolved here
//! first and the operation then acts on a component that is not a link, with
//! `O_NOFOLLOW` or its equivalent so that a link swapped in meanwhile is
//! refused rather than followed.
//!
//! On Linux, `openat2` with `RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS` opens
//! the parent directory, or the whole path when a file or directory is
//! opened (following a last link inside when asked to), in one call when the
//! kernel and any seccomp filter allow it, with the same results; the walk is
//! the fallback. On Windows `\` separates components too, `:` is refused,
//! and links and junctions are opened as reparse points and resolved by the
//! walk.

const std = @import("std");
const builtin = @import("builtin");
const file_ops = @import("file_ops.zig");

const Io = std.Io;
const Dir = Io.Dir;
const File = Io.File;
const native_os = builtin.os.tag;
const is_windows = native_os == .windows;
const is_posix = !is_windows and native_os != .wasi;

/// Longest path accepted, in bytes, as Linux `PATH_MAX` (including the NUL).
pub const max_path_bytes = 4096;
/// Most symbolic links followed while resolving one path, as on Linux.
pub const max_links = 40;

pub const Openat2 = enum(u8) { untested, available, unavailable };

/// Linux: whether `openat2` resolves paths. Tested once; a kernel without it
/// or a seccomp filter that refuses it leaves the walk. Tests set it to run
/// the walk.
pub var openat2_state = std.atomic.Value(Openat2).init(if (native_os == .linux) .untested else .unavailable);

/// The directory that holds the last component of a path, and its name.
pub const Parent = struct {
    dir: Dir,
    /// A single component without separators; "." when the path names `dir`.
    name: []const u8,
    /// The path ended with a separator: the component must be a directory.
    must_be_dir: bool,
};

pub const Resolver = struct {
    io: Io,
    start: Dir,
    /// The rest of the path, right-aligned: `buf[off..max_path_bytes]`,
    /// followed by a NUL. In the walk it is relative to the top handle; when
    /// the kernel resolves the parent it is relative to `start`.
    buf: [max_path_bytes + 1]u8,
    off: usize,
    /// The last component that `parent` returned, as a range of `buf`.
    name_start: usize = 0,
    name_end: usize = 0,
    /// The directory that holds that component.
    holder: Dir,
    links: u8 = 0,
    checked: bool = false,
    kernel: bool,
    /// Handles opened by the walk, innermost last; `start` is below them.
    depth: usize = 0,
    small: [small_depth]Dir = undefined,
    big: std.ArrayListUnmanaged(Dir) = .empty,
    /// The parent directory that `openat2` opened.
    kernel_parent: ?Dir = null,

    const small_depth = 16;

    /// Copies `source` so that later changes to it, such as in guest memory
    /// shared with another thread, cannot change what is resolved.
    pub fn init(r: *Resolver, io: Io, start: Dir, source: []const u8) error{NameTooLong}!void {
        if (source.len >= max_path_bytes) return error.NameTooLong;
        r.* = .{
            .io = io,
            .start = start,
            .buf = undefined,
            .off = max_path_bytes - source.len,
            .holder = start,
            .kernel = openat2Available(start),
        };
        @memcpy(r.buf[r.off..max_path_bytes], source);
        r.buf[max_path_bytes] = 0;
    }

    pub fn deinit(r: *Resolver) void {
        while (r.depth > 0) r.pop();
        r.big.deinit(std.heap.page_allocator);
        r.closeKernelParent();
    }

    /// The copied path, before `parent` has consumed any of it.
    pub fn path(r: *const Resolver) []const u8 {
        return r.buf[r.off..max_path_bytes];
    }

    /// Resolves every component but the last. The result stays valid until
    /// the next call on `r`.
    pub fn parent(r: *Resolver) !Parent {
        if (!r.checked) {
            try r.check();
            r.checked = true;
        }
        if (r.kernel) {
            if (try r.kernelParent()) |p| return p;
            r.kernel = false;
        }
        return r.walkParent();
    }

    /// Replaces the last component returned by `parent` with the text of
    /// the link it names and returns true, or returns false when it is not
    /// a link. Call `parent` again afterwards.
    pub fn followLink(r: *Resolver) !bool {
        if (r.name_start == r.name_end) return false;
        const name = r.buf[r.name_start..r.name_end];
        const room = r.buf[0..r.off];
        const n = r.holder.readLink(r.io, name, room) catch |err| switch (err) {
            error.NotLink, error.FileNotFound, error.NotDir, error.UnsupportedReparsePointType => return false,
            else => |e| return e,
        };
        if (n == room.len) return error.NameTooLong;
        if (n == 0) return error.FileNotFound;
        r.links += 1;
        if (r.links > max_links) return error.SymLinkLoop;
        const text = room[0..n];
        if (isSep(text[0]) or (is_windows and std.mem.indexOfScalar(u8, text, ':') != null))
            return error.Escape;
        if (std.mem.indexOfScalar(u8, text, 0) != null) return error.BadPathName;
        // [text][free][prefix][name][rest] becomes [free][prefix][text][rest].
        const prefix_len = r.name_start - r.off;
        std.mem.copyForwards(u8, r.buf[n..][0..prefix_len], r.buf[r.off..r.name_start]);
        std.mem.rotate(u8, r.buf[0 .. n + prefix_len], n);
        const new_off = r.name_end - n - prefix_len;
        std.mem.copyBackwards(u8, r.buf[new_off..r.name_end], r.buf[0 .. n + prefix_len]);
        r.off = new_off;
        r.closeKernelParent();
        return true;
    }

    /// `parent`, after following a link at the last component when `follow`
    /// is set or the path ends with a separator. The component is checked
    /// to be a directory in the latter case.
    pub fn followedParent(r: *Resolver, follow: bool) !Parent {
        while (true) {
            const p = try r.parent();
            if ((follow or p.must_be_dir) and try r.followLink()) continue;
            if (p.must_be_dir) try requireDir(r.io, p);
            return p;
        }
    }

    fn check(r: *Resolver) !void {
        const p = r.path();
        if (p.len == 0) return error.FileNotFound;
        if (std.mem.indexOfScalar(u8, p, 0) != null) return error.BadPathName;
        if (isSep(p[0])) return error.Escape;
        // Drive-relative names and alternate data streams.
        if (is_windows and std.mem.indexOfScalar(u8, p, ':') != null) return error.Escape;
    }

    fn walkParent(r: *Resolver) !Parent {
        while (true) {
            var i = r.off;
            while (i < max_path_bytes and isSep(r.buf[i])) i += 1;
            if (i == max_path_bytes) return r.found(i, i, true);
            var end = i;
            while (end < max_path_bytes and !isSep(r.buf[end])) end += 1;
            const name = r.buf[i..end];
            var after = end;
            while (after < max_path_bytes and isSep(r.buf[after])) after += 1;
            if (std.mem.eql(u8, name, ".")) {
                r.off = end;
                continue;
            }
            if (std.mem.eql(u8, name, "..")) {
                if (r.depth == 0) return error.Escape;
                r.pop();
                r.off = end;
                continue;
            }
            r.off = i;
            if (after == max_path_bytes) return r.found(i, end, end != max_path_bytes);
            _ = r.found(i, end, false);
            const opened = r.top().openDir(r.io, name, .{ .follow_symlinks = false }) catch |err| switch (err) {
                error.SymLinkLoop, error.NotDir => {
                    if (try r.followLink()) continue;
                    return err;
                },
                else => |e| return e,
            };
            if (is_windows and try isLink(r.io, opened)) {
                if (try r.followLink()) continue;
                return error.NotDir;
            }
            try r.push(opened);
            r.off = end;
        }
    }

    fn found(r: *Resolver, start: usize, end: usize, must_be_dir: bool) Parent {
        r.name_start = start;
        r.name_end = end;
        r.holder = r.top();
        return .{
            .dir = r.holder,
            .name = if (start == end) "." else r.buf[start..end],
            .must_be_dir = must_be_dir,
        };
    }

    /// Opens the parent directory with `openat2`, or returns null when the
    /// walk has to do it.
    fn kernelParent(r: *Resolver) !?Parent {
        if (native_os != .linux) return null;
        r.closeKernelParent();
        var end: usize = max_path_bytes;
        while (end > r.off and isSep(r.buf[end - 1])) end -= 1;
        var start = end;
        while (start > r.off and !isSep(r.buf[start - 1])) start -= 1;
        const name = r.buf[start..end];
        const dot = std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..");
        // The directory part: everything before the name, or the whole path
        // when it ends in `.` or `..`.
        const dir_end = if (dot) max_path_bytes else start;
        // Only `.` components: the parent is the start itself.
        var trivial = true;
        var run: usize = 0;
        for (r.buf[r.off..dir_end]) |c| {
            run = if (isSep(c)) 0 else run + 1;
            if (run > 1 or (run == 1 and c != '.')) trivial = false;
        }
        if (!trivial) {
            // `dir_end` is a separator or the NUL after the path.
            const saved = r.buf[dir_end];
            r.buf[dir_end] = 0;
            defer r.buf[dir_end] = saved;
            const flags: std.os.linux.O = .{ .PATH = true, .DIRECTORY = true, .CLOEXEC = true };
            const fd = try openat2(r.start, @ptrCast(&r.buf[r.off]), flags, 0) orelse return null;
            r.kernel_parent = .{ .handle = fd };
        }
        r.holder = r.kernel_parent orelse r.start;
        if (dot) {
            r.name_start = max_path_bytes;
            r.name_end = max_path_bytes;
        } else {
            r.name_start = start;
            r.name_end = end;
        }
        return .{
            .dir = r.holder,
            .name = if (dot) "." else name,
            .must_be_dir = dot or end != max_path_bytes,
        };
    }

    /// Opens the whole path with `openat2`, or returns null when the walk
    /// has to resolve it.
    fn kernelOpen(r: *Resolver, flags: std.os.linux.O, mode: std.posix.mode_t) !?std.posix.fd_t {
        if (native_os != .linux or !r.kernel) return null;
        if (!r.checked) {
            try r.check();
            r.checked = true;
        }
        return openat2(r.start, @ptrCast(&r.buf[r.off]), flags, mode);
    }

    fn closeKernelParent(r: *Resolver) void {
        if (r.kernel_parent) |d| d.close(r.io);
        r.kernel_parent = null;
    }

    fn top(r: *const Resolver) Dir {
        if (r.depth == 0) return r.start;
        const i = r.depth - 1;
        return if (i < small_depth) r.small[i] else r.big.items[i - small_depth];
    }

    fn push(r: *Resolver, d: Dir) !void {
        if (r.depth < small_depth) {
            r.small[r.depth] = d;
        } else {
            r.big.append(std.heap.page_allocator, d) catch {
                d.close(r.io);
                return error.SystemResources;
            };
        }
        r.depth += 1;
    }

    fn pop(r: *Resolver) void {
        r.depth -= 1;
        const d = if (r.depth < small_depth) r.small[r.depth] else r.big.pop().?;
        d.close(r.io);
    }
};

const OpenHow = extern struct { flags: u64, mode: u64, resolve: u64 };
const resolve_no_magiclinks: u64 = 0x02;
const resolve_beneath: u64 = 0x08;

fn openat2Available(start: Dir) bool {
    if (native_os != .linux) return false;
    switch (openat2_state.load(.monotonic)) {
        .available => return true,
        .unavailable => return false,
        .untested => {},
    }
    const how: OpenHow = .{
        .flags = @as(u32, @bitCast(std.os.linux.O{ .PATH = true, .DIRECTORY = true, .CLOEXEC = true })),
        .mode = 0,
        .resolve = resolve_beneath | resolve_no_magiclinks,
    };
    const rc = std.os.linux.syscall4(.openat2, @bitCast(@as(isize, start.handle)), @intFromPtr("."), @intFromPtr(&how), @sizeOf(OpenHow));
    const ok = std.os.linux.errno(rc) == .SUCCESS;
    if (ok) _ = std.os.linux.close(@intCast(rc));
    openat2_state.store(if (ok) .available else .unavailable, .monotonic);
    return ok;
}

/// `openat2` below `start`, or null when the walk has to resolve the path:
/// a rename raced with `..` (EAGAIN), or the call is refused.
fn openat2(start: Dir, path: [*:0]const u8, flags: std.os.linux.O, mode: std.posix.mode_t) !?std.posix.fd_t {
    const linux = std.os.linux;
    const how: OpenHow = .{
        .flags = @as(u32, @bitCast(flags)),
        .mode = mode,
        .resolve = resolve_beneath | resolve_no_magiclinks,
    };
    while (true) {
        const rc = linux.syscall4(.openat2, @bitCast(@as(isize, start.handle)), @intFromPtr(path), @intFromPtr(&how), @sizeOf(OpenHow));
        switch (linux.errno(rc)) {
            .SUCCESS => return @intCast(rc),
            .INTR => continue,
            .XDEV => return error.Escape,
            .AGAIN => return null,
            .NOSYS, .INVAL, .@"2BIG" => {
                openat2_state.store(.unavailable, .monotonic);
                return null;
            },
            .LOOP => return error.SymLinkLoop,
            .NOENT => return error.FileNotFound,
            .NOTDIR => return error.NotDir,
            .ISDIR => return error.IsDir,
            .EXIST => return error.PathAlreadyExists,
            .ACCES => return error.AccessDenied,
            .PERM => return error.PermissionDenied,
            .NAMETOOLONG => return error.NameTooLong,
            .MFILE => return error.ProcessFdQuotaExceeded,
            .NFILE => return error.SystemFdQuotaExceeded,
            .NOMEM => return error.SystemResources,
            .NOSPC => return error.NoSpaceLeft,
            .DQUOT => return error.DiskQuota,
            .ROFS => return error.ReadOnlyFileSystem,
            .TXTBSY => return error.FileBusy,
            .BUSY => return error.DeviceBusy,
            .FBIG, .OVERFLOW => return error.FileTooBig,
            .NODEV, .NXIO => return error.NoDevice,
            .ILSEQ => return error.BadPathName,
            else => |e| return std.posix.unexpectedErrno(e),
        }
    }
}

fn isSep(c: u8) bool {
    return c == '/' or (is_windows and c == '\\');
}

/// Windows opens a link itself when asked not to follow it; this tells,
/// and closes `d` unless it is a directory to keep.
fn isLink(io: Io, d: Dir) !bool {
    const st = d.stat(io) catch |err| {
        d.close(io);
        return err;
    };
    if (st.kind != .sym_link) return false;
    d.close(io);
    return true;
}

/// Whether `f`, which Windows opened without following, is a link. This
/// query needs no access right, but `stat` fails on a file that is open for
/// writing only.
fn isLinkFile(f: File) !bool {
    const windows = std.os.windows;
    var buf: [windows.MAXIMUM_REPARSE_DATA_BUFFER_SIZE]u8 align(@alignOf(windows.REPARSE_DATA_BUFFER)) = undefined;
    var iosb: windows.IO_STATUS_BLOCK = undefined;
    return switch (windows.ntdll.NtFsControlFile(f.handle, null, null, null, &iosb, .GET_REPARSE_POINT, null, 0, &buf, buf.len)) {
        .SUCCESS => @as(*const windows.REPARSE_DATA_BUFFER, @ptrCast(&buf)).ReparseTag.IsSurrogate,
        // The last two: a file system without links.
        .NOT_A_REPARSE_POINT, .INVALID_DEVICE_REQUEST, .NOT_SUPPORTED => false,
        .ACCESS_DENIED => error.AccessDenied,
        else => |status| windows.unexpectedStatus(status),
    };
}

fn requireDir(io: Io, p: Parent) !void {
    const st = try p.dir.statFile(io, p.name, .{ .follow_symlinks = false });
    if (st.kind != .directory) return error.NotDir;
}

/// Linux `unlink` of a name with a trailing separator.
fn unlinkSeparatorError(io: Io, p: Parent) anyerror {
    const st = p.dir.statFile(io, p.name, .{ .follow_symlinks = false }) catch |err| return err;
    return if (st.kind == .directory) error.IsDir else error.NotDir;
}

/// Linux `link` and `symlink` to a name with a trailing separator.
fn createSeparatorError(io: Io, p: Parent) anyerror {
    _ = p.dir.statFile(io, p.name, .{ .follow_symlinks = false }) catch |err| return err;
    return error.PathAlreadyExists;
}

pub fn statFile(r: *Resolver, follow: bool) !File.Stat {
    while (true) {
        const p = try r.parent();
        const st = try p.dir.statFile(r.io, p.name, .{ .follow_symlinks = false });
        if (st.kind == .sym_link and (follow or p.must_be_dir) and try r.followLink()) continue;
        if (p.must_be_dir and st.kind != .directory) return error.NotDir;
        return st;
    }
}

pub fn openDir(r: *Resolver, options: Dir.OpenOptions) !Dir {
    const follow = options.follow_symlinks;
    if (native_os == .linux) {
        const flags: std.os.linux.O = .{
            .DIRECTORY = true,
            .NOFOLLOW = !follow,
            .CLOEXEC = true,
            .PATH = !options.iterate,
        };
        if (try r.kernelOpen(flags, 0)) |fd| return .{ .handle = fd };
    }
    var opts = options;
    opts.follow_symlinks = false;
    while (true) {
        const p = try r.parent();
        const d = p.dir.openDir(r.io, p.name, opts) catch |err| switch (err) {
            error.SymLinkLoop, error.NotDir => {
                if ((follow or p.must_be_dir) and try r.followLink()) continue;
                return err;
            },
            else => |e| return e,
        };
        if (is_windows and try isLink(r.io, d)) {
            if ((follow or p.must_be_dir) and try r.followLink()) continue;
            return error.SymLinkLoop;
        }
        return d;
    }
}

pub fn openFile(r: *Resolver, options: Dir.OpenFileOptions) !File {
    const follow = options.follow_symlinks;
    if (native_os == .linux) {
        var flags: std.os.linux.O = .{
            .ACCMODE = switch (options.mode) {
                .read_only => .RDONLY,
                .write_only => .WRONLY,
                .read_write => .RDWR,
            },
            .NOFOLLOW = !follow,
            .CLOEXEC = true,
            .NOCTTY = !options.allow_ctty,
            .PATH = options.path_only,
        };
        if (@hasField(std.os.linux.O, "LARGEFILE")) flags.LARGEFILE = true;
        if (try r.kernelOpen(flags, 0)) |fd| return .{ .handle = fd, .flags = .{ .nonblocking = false } };
    }
    var opts = options;
    opts.follow_symlinks = false;
    while (true) {
        const p = try r.parent();
        const f = p.dir.openFile(r.io, p.name, opts) catch |err| switch (err) {
            error.SymLinkLoop => {
                if ((follow or p.must_be_dir) and try r.followLink()) continue;
                return err;
            },
            else => |e| return e,
        };
        errdefer f.close(r.io);
        if (is_windows and try isLinkFile(f)) {
            if (!(follow or p.must_be_dir) or !try r.followLink()) return error.SymLinkLoop;
            f.close(r.io);
            continue;
        }
        if (p.must_be_dir) {
            // Windows does not open a directory for writing.
            if (is_windows and options.mode != .read_only) return error.NotDir;
            if ((try f.stat(r.io)).kind != .directory) return error.NotDir;
        }
        return f;
    }
}

/// Opens or creates a regular file. A link at the last component is
/// followed only when `follow` is set and the open is not exclusive.
pub fn createFile(r: *Resolver, options: Dir.CreateFileOptions, follow: bool) !File {
    if (native_os == .linux) {
        var flags: std.os.linux.O = .{
            .ACCMODE = if (options.read) .RDWR else .WRONLY,
            .CREAT = true,
            .TRUNC = options.truncate,
            .EXCL = options.exclusive,
            .NOFOLLOW = !follow,
            .CLOEXEC = true,
        };
        if (@hasField(std.os.linux.O, "LARGEFILE")) flags.LARGEFILE = true;
        if (try r.kernelOpen(flags, options.permissions.toMode())) |fd| return .{ .handle = fd, .flags = .{ .nonblocking = false } };
    }
    var races: u8 = 0;
    while (true) {
        const p = try r.parent();
        if (p.must_be_dir) return error.IsDir;
        if (is_posix) {
            var flags: std.posix.O = .{
                .ACCMODE = if (options.read) .RDWR else .WRONLY,
                .CREAT = true,
                .TRUNC = options.truncate,
                .EXCL = options.exclusive,
                .NOFOLLOW = true,
                .CLOEXEC = true,
            };
            if (@hasField(std.posix.O, "LARGEFILE")) flags.LARGEFILE = true;
            const fd = std.posix.openat(p.dir.handle, p.name, flags, options.permissions.toMode()) catch |err| switch (err) {
                error.SymLinkLoop => {
                    if (follow and try r.followLink()) continue;
                    return err;
                },
                else => |e| return e,
            };
            return .{ .handle = fd, .flags = .{ .nonblocking = false } };
        }
        // Without a portable O_NOFOLLOW for creating: open what exists
        // without following, else create exclusively, which never follows.
        if (!options.exclusive) {
            if (p.dir.openFile(r.io, p.name, .{
                .mode = if (options.read) .read_write else .write_only,
                .follow_symlinks = false,
            })) |f| {
                errdefer f.close(r.io);
                if (is_windows and try isLinkFile(f)) {
                    if (!follow or !try r.followLink()) return error.SymLinkLoop;
                    f.close(r.io);
                    continue;
                }
                if (options.truncate) try f.setLength(r.io, 0);
                return f;
            } else |err| switch (err) {
                error.FileNotFound => {},
                error.SymLinkLoop => {
                    if (follow and try r.followLink()) continue;
                    return err;
                },
                else => |e| return e,
            }
        }
        return p.dir.createFile(r.io, p.name, .{
            .read = options.read,
            .truncate = false,
            .exclusive = true,
            .permissions = options.permissions,
        }) catch |err| switch (err) {
            error.PathAlreadyExists => {
                races += 1;
                if (options.exclusive or races > 8) return err;
                continue;
            },
            else => |e| return e,
        };
    }
}

pub fn createDir(r: *Resolver, permissions: Dir.Permissions) !void {
    const p = try r.parent();
    try p.dir.createDir(r.io, p.name, permissions);
}

pub fn deleteFile(r: *Resolver) !void {
    const p = try r.parent();
    if (p.must_be_dir) return unlinkSeparatorError(r.io, p);
    try p.dir.deleteFile(r.io, p.name);
}

pub fn deleteDir(r: *Resolver) !void {
    const p = try r.parent();
    // POSIX `rmdir` of `.` is EINVAL, which the standard library reports
    // as a programming error.
    if (std.mem.eql(u8, p.name, ".")) return error.BadPathName;
    try p.dir.deleteDir(r.io, p.name);
}

pub fn rename(old: *Resolver, new: *Resolver) !void {
    const po = try old.parent();
    const pn = try new.parent();
    const dots = std.mem.eql(u8, po.name, ".") or std.mem.eql(u8, pn.name, ".");
    if ((po.must_be_dir or pn.must_be_dir) and !dots) try requireDir(old.io, po);
    try Dir.rename(po.dir, po.name, pn.dir, pn.name, old.io);
}

/// A link at the last component of `old` is followed when `follow` is set;
/// the operation itself never follows one.
pub fn hardLink(old: *Resolver, new: *Resolver, follow: bool) !void {
    const po = try old.followedParent(follow);
    const pn = try new.parent();
    if (pn.must_be_dir) return createSeparatorError(new.io, pn);
    // The standard library has no hard links on Windows.
    if (is_windows) return file_ops.hardLinkWindows(po.dir.handle, po.name, pn.dir.handle, pn.name);
    try Dir.hardLink(po.dir, po.name, pn.dir, pn.name, old.io, .{ .follow_symlinks = false });
}

/// Creates a link holding `target`, which is stored as given and not
/// resolved here.
pub fn symLink(r: *Resolver, target: []const u8) !void {
    const p = try r.parent();
    if (p.must_be_dir) return createSeparatorError(r.io, p);
    try p.dir.symLink(r.io, target, p.name, .{});
}

pub fn readLink(r: *Resolver, buffer: []u8) !usize {
    const p = try r.parent();
    if (p.must_be_dir) {
        _ = try r.followedParent(true);
        return error.NotLink;
    }
    if (is_windows and buffer.len < std.fs.max_path_bytes) {
        // Windows refuses a buffer shorter than the target; POSIX cuts the
        // target off.
        const full = try std.heap.page_allocator.alloc(u8, std.fs.max_path_bytes);
        defer std.heap.page_allocator.free(full);
        const n = try p.dir.readLink(r.io, p.name, full);
        const m = @min(n, buffer.len);
        @memcpy(buffer[0..m], full[0..m]);
        return m;
    }
    return p.dir.readLink(r.io, p.name, buffer);
}

pub fn setTimestamps(r: *Resolver, options: Dir.SetTimestampsOptions) !void {
    const p = try r.followedParent(options.follow_symlinks);
    // The standard library panics on these two.
    if (is_windows) return file_ops.setTimesAtWindows(p.dir.handle, p.name, .{
        .CreationTime = 0,
        .LastAccessTime = windowsTime(options.access_timestamp),
        .LastWriteTime = windowsTime(options.modify_timestamp),
        .ChangeTime = 0,
        .FileAttributes = .{},
    });
    if (native_os == .wasi and !builtin.link_libc) return error.OperationUnsupported;
    var opts = options;
    opts.follow_symlinks = false;
    try p.dir.setTimestamps(r.io, p.name, opts);
}

/// Sets the timestamps of the open file or directory `h`, also when it was
/// opened only for reading.
pub fn setTimestampsOf(io: Io, h: File.Handle, access: File.SetTimestamp, modify: File.SetTimestamp) !void {
    if (is_windows) return file_ops.setBasicInformationWindows(h, .{
        .CreationTime = 0,
        .LastAccessTime = windowsTime(access),
        .LastWriteTime = windowsTime(modify),
        .ChangeTime = 0,
        .FileAttributes = .{},
    });
    const file: File = .{ .handle = h, .flags = .{ .nonblocking = false } };
    try file.setTimestamps(io, .{ .access_timestamp = access, .modify_timestamp = modify });
}

/// A Windows file time for `FILE_BASIC_INFORMATION`, where 0 leaves the
/// time unchanged.
fn windowsTime(t: File.SetTimestamp) i64 {
    const windows = std.os.windows;
    return switch (t) {
        .unchanged => 0,
        .now => windows.ntdll.RtlGetSystemTimePrecise(),
        .new => |ts| windows.toSysTime(ts),
    };
}

test {
    _ = @import("beneath_test.zig");
}
