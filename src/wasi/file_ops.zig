//! Operations on open host files and directories for the Preview 1
//! functions. Linux and macOS share one implementation through the POSIX
//! layer of the standard library. Windows uses the native API where the
//! standard library has no counterpart or would stop the process on input
//! that a guest controls. Every function returns a WASI errno.

const std = @import("std");
const builtin = @import("builtin");
const wasi = @import("wasi.zig");

const native_os = builtin.os.tag;
const is_windows = native_os == .windows;
/// Linux and macOS; the WebAssembly build has none of these functions.
const is_posix = !is_windows and native_os != .wasi;
const posix = std.posix;
const windows = std.os.windows;

pub const Handle = posix.fd_t;

/// Largest single transfer, as Linux allows.
const max_io: usize = 0x7fff_f000;

fn code(e: wasi.Errno) i32 {
    return @intCast(@backingInt(e));
}

/// The WASI errno for a POSIX errno; one without a counterpart is `inval`.
pub fn fromPosix(e: anytype) i32 {
    if (comptime @hasField(@TypeOf(e), "NOTSUP")) {
        if (e == .NOTSUP) return code(.notsup);
    }
    return switch (e) {
        .SUCCESS => 0,
        .BADF => code(.badf),
        .INVAL => code(.inval),
        .ACCES => code(.acces),
        .PERM => code(.perm),
        .NOSPC => code(.nospc),
        .ROFS => code(.rofs),
        .ISDIR => code(.isdir),
        .NOTDIR => code(.notdir),
        .NOTEMPTY => code(.notempty),
        .NOENT => code(.noent),
        .EXIST => code(.exist),
        .FBIG => code(.fbig),
        .IO => code(.io),
        .SPIPE => code(.spipe),
        .OPNOTSUPP => code(.notsup),
        .DQUOT => code(.dquot),
        .NXIO => code(.nxio),
        .LOOP => code(.loop),
        .NAMETOOLONG => code(.nametoolong),
        .XDEV => code(.xdev),
        .MLINK => code(.mlink),
        .AGAIN => code(.again),
        .INTR => code(.intr),
        .CONNABORTED => code(.connaborted),
        .CONNRESET => code(.connreset),
        .CONNREFUSED => code(.connrefused),
        .NOTCONN => code(.notconn),
        .NOTSOCK => code(.notsock),
        .PIPE => code(.pipe),
        .NOBUFS => code(.nobufs),
        .NOMEM => code(.nomem),
        .MFILE => code(.mfile),
        .NFILE => code(.nfile),
        .MSGSIZE => code(.msgsize),
        .HOSTUNREACH => code(.hostunreach),
        .NETUNREACH => code(.netunreach),
        .NETDOWN => code(.netdown),
        .FAULT => code(.fault),
        else => code(.inval),
    };
}

/// What an I/O operation did: the number of bytes, or an errno.
pub const Count = union(enum) {
    n: usize,
    err: i32,
};

/// Reads at `offset` without moving the file position.
pub fn pread(h: Handle, buf: []u8, offset: u64) Count {
    const len = @min(buf.len, max_io);
    if (is_windows) return transferWindows(h, .read, buf.ptr, len, offset);
    if (!is_posix) return .{ .err = code(.nosys) };
    const off = std.math.cast(posix.off_t, offset) orelse return .{ .err = code(.inval) };
    const rc = posix.system.pread(h, buf.ptr, len, off);
    return switch (posix.errno(rc)) {
        .SUCCESS => .{ .n = @intCast(rc) },
        else => |e| .{ .err = fromPosix(e) },
    };
}

/// Writes at `offset` without moving the file position. A descriptor in
/// append mode writes at the end, as Linux does and Wasmtime everywhere.
pub fn pwrite(h: Handle, buf: []const u8, offset: u64, append: bool) Count {
    const len = @min(buf.len, max_io);
    if (is_windows) return transferWindows(h, .write, @constCast(buf.ptr), len, if (append) null else offset);
    if (!is_posix) return .{ .err = code(.nosys) };
    var off = std.math.cast(posix.off_t, offset) orelse return .{ .err = code(.inval) };
    if (native_os != .linux and append) {
        // macOS writes at the offset even in append mode.
        var st: std.c.Stat = undefined;
        if (std.c.fstat(h, &st) != 0) return .{ .err = fromPosix(posix.errno(@as(c_int, -1))) };
        off = st.size;
    }
    const rc = posix.system.pwrite(h, buf.ptr, len, off);
    return switch (posix.errno(rc)) {
        .SUCCESS => .{ .n = @intCast(rc) },
        else => |e| .{ .err = fromPosix(e) },
    };
}

/// Windows: writes at the end of the file and leaves the position after
/// the data, as a write to a descriptor in append mode does elsewhere.
pub fn appendWindows(h: Handle, buf: []const u8) Count {
    var iosb: windows.IO_STATUS_BLOCK = undefined;
    const to_end: windows.LARGE_INTEGER = -1; // FILE_WRITE_TO_END_OF_FILE
    const len: u32 = @intCast(@min(buf.len, max_io));
    const status = windows.ntdll.NtWriteFile(h, null, null, null, &iosb, buf.ptr, len, &to_end, null);
    return switch (status) {
        .SUCCESS => .{ .n = iosb.Information },
        else => .{ .err = fromNtstatusIo(status) },
    };
}

const Direction = enum { read, write };

/// A positional transfer that restores the position, which Windows moves.
/// `offset` null writes at the end of the file.
fn transferWindows(h: Handle, dir: Direction, ptr: [*]u8, len: usize, offset: ?u64) Count {
    const at: windows.LARGE_INTEGER = if (offset) |o|
        std.math.cast(windows.LARGE_INTEGER, o) orelse return .{ .err = code(.inval) }
    else
        -1; // FILE_WRITE_TO_END_OF_FILE
    var pos: windows.FILE.POSITION_INFORMATION = undefined;
    var iosb: windows.IO_STATUS_BLOCK = undefined;
    const saved = windows.ntdll.NtQueryInformationFile(h, &iosb, &pos, @sizeOf(@TypeOf(pos)), .Position) == .SUCCESS;
    const status = switch (dir) {
        .read => windows.ntdll.NtReadFile(h, null, null, null, &iosb, @ptrCast(ptr), @intCast(len), &at, null),
        .write => windows.ntdll.NtWriteFile(h, null, null, null, &iosb, @ptrCast(ptr), @intCast(len), &at, null),
    };
    const result: Count = switch (status) {
        .SUCCESS => .{ .n = iosb.Information },
        .END_OF_FILE => .{ .n = 0 },
        else => .{ .err = fromNtstatusIo(status) },
    };
    if (saved) {
        var restore_iosb: windows.IO_STATUS_BLOCK = undefined;
        _ = windows.ntdll.NtSetInformationFile(h, &restore_iosb, &pos, @sizeOf(@TypeOf(pos)), .Position);
    }
    return result;
}

/// Reading, writing or resizing a Windows file.
fn fromNtstatusIo(status: windows.NTSTATUS) i32 {
    return switch (status) {
        // A handle without the access, as `EBADF` on POSIX.
        .ACCESS_DENIED, .INVALID_HANDLE => code(.badf),
        .DISK_FULL => code(.nospc),
        .FILE_LOCK_CONFLICT, .LOCK_NOT_GRANTED, .SHARING_VIOLATION => code(.busy),
        .INVALID_PARAMETER => code(.inval),
        .INSUFFICIENT_RESOURCES, .NO_MEMORY => code(.nomem),
        .PIPE_BROKEN, .PIPE_CLOSING => code(.pipe),
        .FILE_IS_A_DIRECTORY => code(.isdir),
        .INVALID_DEVICE_REQUEST, .NOT_SUPPORTED => code(.notsup),
        else => code(.io),
    };
}

/// Changing the metadata of a Windows file.
fn fromNtstatusMeta(status: windows.NTSTATUS) i32 {
    return switch (status) {
        .ACCESS_DENIED => code(.acces),
        .INVALID_HANDLE => code(.badf),
        .INVALID_PARAMETER => code(.inval),
        .DISK_FULL => code(.nospc),
        .MEDIA_WRITE_PROTECTED => code(.rofs),
        .INVALID_DEVICE_REQUEST, .NOT_SUPPORTED => code(.notsup),
        else => code(.io),
    };
}

/// Sets the length of a file.
pub fn setSize(h: Handle, size: u64) i32 {
    const len = std.math.cast(i64, size) orelse return code(.fbig);
    if (is_windows) {
        var info: windows.FILE.END_OF_FILE_INFORMATION = .{ .EndOfFile = len };
        var iosb: windows.IO_STATUS_BLOCK = undefined;
        return switch (windows.ntdll.NtSetInformationFile(h, &iosb, &info, @sizeOf(@TypeOf(info)), .EndOfFile)) {
            .SUCCESS => 0,
            // Not open for writing, which POSIX reports as `EINVAL`.
            .ACCESS_DENIED => code(.inval),
            .INVALID_PARAMETER => code(.fbig),
            else => |status| fromNtstatusMeta(status),
        };
    }
    if (!is_posix) return code(.nosys);
    return fromPosix(posix.errno(posix.system.ftruncate(h, len)));
}

/// New access and modification times in nanoseconds, with the
/// `FSTFLAGS_*` bits that tell which to set and which to set to now.
pub const Times = struct {
    atim: u64,
    mtim: u64,
    flags: u16,

    fn timespec(ns: u64, flags: u16, set_bit: u16, now_bit: u16) posix.timespec {
        if ((flags & now_bit) != 0) return posix.UTIME.NOW;
        if ((flags & set_bit) == 0) return posix.UTIME.OMIT;
        return .{
            .sec = @intCast(ns / std.time.ns_per_s),
            .nsec = @intCast(ns % std.time.ns_per_s),
        };
    }

    /// For `futimens` and `utimensat`.
    pub fn posixTimes(t: Times) [2]posix.timespec {
        return .{
            timespec(t.atim, t.flags, wasi.FSTFLAGS_ATIM, wasi.FSTFLAGS_ATIM_NOW),
            timespec(t.mtim, t.flags, wasi.FSTFLAGS_MTIM, wasi.FSTFLAGS_MTIM_NOW),
        };
    }

    /// Windows file times count 100 ns from 1601; 0 leaves a time alone.
    fn fileTime(ns: u64, flags: u16, set_bit: u16, now_bit: u16, now: i64) i64 {
        if ((flags & now_bit) != 0) return now;
        if ((flags & set_bit) == 0) return 0;
        return @as(i64, @intCast(ns / 100)) - std.time.epoch.windows * (std.time.ns_per_s / 100);
    }

    pub fn basicInformation(t: Times) windows.FILE.BASIC_INFORMATION {
        const now = if ((t.flags & (wasi.FSTFLAGS_ATIM_NOW | wasi.FSTFLAGS_MTIM_NOW)) != 0)
            windows.ntdll.RtlGetSystemTimePrecise()
        else
            0;
        return .{
            .CreationTime = 0,
            .LastAccessTime = fileTime(t.atim, t.flags, wasi.FSTFLAGS_ATIM, wasi.FSTFLAGS_ATIM_NOW, now),
            .LastWriteTime = fileTime(t.mtim, t.flags, wasi.FSTFLAGS_MTIM, wasi.FSTFLAGS_MTIM_NOW, now),
            .ChangeTime = 0,
            .FileAttributes = .{},
        };
    }
};

/// Sets the times of an open file or directory.
pub fn setTimes(h: Handle, times: Times) i32 {
    if (is_windows) return setTimesWindows(h, times);
    if (!is_posix) return code(.nosys);
    const ts = times.posixTimes();
    return fromPosix(posix.errno(posix.system.futimens(h, &ts)));
}

fn setTimesWindows(h: Handle, times: Times) i32 {
    const status = setInformationWindows(h, times.basicInformation());
    return if (status == .SUCCESS) 0 else fromNtstatusMeta(status);
}

/// Windows: sets the times of the open file or directory `h`, like
/// `setTimes`.
pub fn setBasicInformationWindows(h: Handle, info: windows.FILE.BASIC_INFORMATION) PathError!void {
    return pathStatus(setInformationWindows(h, info));
}

fn setInformationWindows(h: Handle, info: windows.FILE.BASIC_INFORMATION) windows.NTSTATUS {
    var copy = info;
    var iosb: windows.IO_STATUS_BLOCK = undefined;
    const status = windows.ntdll.NtSetInformationFile(h, &iosb, &copy, @sizeOf(@TypeOf(copy)), .Basic);
    if (status != .ACCESS_DENIED) return status;
    // A handle opened for reading lacks the right to change attributes,
    // which POSIX does not ask for; open the same file again with it.
    var again: Handle = undefined;
    const opened = openWindows(h, &.{}, write_attributes, .any, &again);
    if (opened != .SUCCESS) return opened;
    defer windows.CloseHandle(again);
    return windows.ntdll.NtSetInformationFile(again, &iosb, &copy, @sizeOf(@TypeOf(copy)), .Basic);
}

pub const write_attributes: windows.ACCESS_MASK = .{
    .SPECIFIC = .{ .FILE = .{ .WRITE_ATTRIBUTES = true } },
    .STANDARD = .{ .SYNCHRONIZE = true },
};

pub const OpenFilter = enum { any, file, dir };

/// Opens `name`, a single component, relative to the directory `dir`
/// without following a link at it. An empty name opens `dir` itself.
pub fn openWindows(dir: Handle, name: []const u16, access: windows.ACCESS_MASK, filter: OpenFilter, out: *Handle) windows.NTSTATUS {
    const attr: windows.OBJECT.ATTRIBUTES = .{
        .RootDirectory = dir,
        .Attributes = .{},
        .ObjectName = @constCast(&windows.UNICODE_STRING.init(name)),
        .SecurityDescriptor = null,
    };
    var iosb: windows.IO_STATUS_BLOCK = undefined;
    return windows.ntdll.NtCreateFile(out, access, &attr, &iosb, null, .{ .NORMAL = true }, .VALID_FLAGS, .OPEN, .{
        .DIRECTORY_FILE = filter == .dir,
        .NON_DIRECTORY_FILE = filter == .file,
        .IO = .SYNCHRONOUS_NONALERT,
        .OPEN_REPARSE_POINT = true,
    }, null, 0);
}

/// Windows: sets the times of `name` in `dir` without following a link.
pub fn setTimesAtWindows(dir: Handle, name: []const u8, info: windows.FILE.BASIC_INFORMATION) PathError!void {
    var name_w: [windows.NAME_MAX]u16 = undefined;
    var h: Handle = undefined;
    try pathStatus(openWindows(dir, try componentW(name, &name_w), write_attributes, .any, &h));
    defer windows.CloseHandle(h);
    var copy = info;
    var iosb: windows.IO_STATUS_BLOCK = undefined;
    try pathStatus(windows.ntdll.NtSetInformationFile(h, &iosb, &copy, @sizeOf(@TypeOf(copy)), .Basic));
}

/// Windows: makes `new_name` in `new_dir` a hard link to `name` in `dir`,
/// which is not followed.
pub fn hardLinkWindows(dir: Handle, name: []const u8, new_dir: Handle, new_name: []const u8) PathError!void {
    var name_w: [windows.NAME_MAX]u16 = undefined;
    var new_w: [windows.NAME_MAX]u16 = undefined;
    const target = try componentW(new_name, &new_w);
    if (target.len == 0) return error.PathAlreadyExists;
    var h: Handle = undefined;
    try pathStatus(openWindows(dir, try componentW(name, &name_w), write_attributes, .any, &h));
    defer windows.CloseHandle(h);
    // FILE_LINK_INFORMATION has the layout of FILE_RENAME_INFORMATION.
    var info: windows.FILE.RENAME_INFORMATION = .init(.{ .RootDirectory = new_dir, .FileName = target });
    const buf = info.toBuffer();
    var iosb: windows.IO_STATUS_BLOCK = undefined;
    return switch (windows.ntdll.NtSetInformationFile(h, &iosb, buf.ptr, @intCast(buf.len), .Link)) {
        // Hard links to directories do not exist; Linux says `EPERM`.
        .FILE_IS_A_DIRECTORY => error.PermissionDenied,
        else => |status| pathStatus(status),
    };
}

/// Errors of the Windows path helpers, named as in the standard library.
pub const PathError = error{
    AccessDenied,
    BadPathName,
    CrossDevice,
    FileBusy,
    FileNotFound,
    IsDir,
    LinkQuotaExceeded,
    NameTooLong,
    NoSpaceLeft,
    NotDir,
    OperationUnsupported,
    PathAlreadyExists,
    PermissionDenied,
    ReadOnlyFileSystem,
    Unexpected,
};

fn pathStatus(status: windows.NTSTATUS) PathError!void {
    return switch (status) {
        .SUCCESS => {},
        .OBJECT_NAME_NOT_FOUND, .OBJECT_PATH_NOT_FOUND, .DELETE_PENDING => error.FileNotFound,
        .ACCESS_DENIED, .CANNOT_DELETE => error.AccessDenied,
        .OBJECT_NAME_INVALID, .OBJECT_PATH_SYNTAX_BAD, .INVALID_PARAMETER => error.BadPathName,
        .OBJECT_NAME_COLLISION => error.PathAlreadyExists,
        .NOT_SAME_DEVICE => error.CrossDevice,
        .TOO_MANY_LINKS => error.LinkQuotaExceeded,
        .SHARING_VIOLATION => error.FileBusy,
        .FILE_IS_A_DIRECTORY => error.IsDir,
        .NOT_A_DIRECTORY => error.NotDir,
        .DISK_FULL => error.NoSpaceLeft,
        .MEDIA_WRITE_PROTECTED => error.ReadOnlyFileSystem,
        .INVALID_DEVICE_REQUEST, .NOT_SUPPORTED => error.OperationUnsupported,
        else => error.Unexpected,
    };
}

/// One component as WTF-16; "." becomes empty, which names the directory.
fn componentW(name: []const u8, buf: *[windows.NAME_MAX]u16) PathError![]const u16 {
    if (std.mem.eql(u8, name, ".")) return buf[0..0];
    const len = std.unicode.calcWtf16LeLen(name) catch return error.BadPathName;
    if (len > buf.len) return error.NameTooLong;
    return buf[0 .. std.unicode.wtf8ToWtf16Le(buf, name) catch return error.BadPathName];
}

/// The APPEND and NONBLOCK flags of a POSIX descriptor. Windows has none;
/// the descriptor entry keeps them there.
pub fn hostFdflags(h: Handle) ?u16 {
    if (!is_posix) return null;
    const rc = fcntl(h, posix.F.GETFL, 0);
    if (posix.errno(rc) != .SUCCESS) return null;
    const o: posix.O = @bitCast(fcntlBits(rc));
    var flags: u16 = 0;
    if (o.APPEND) flags |= wasi.FDFLAGS_APPEND;
    if (o.NONBLOCK) flags |= wasi.FDFLAGS_NONBLOCK;
    return flags;
}

/// Sets the APPEND and NONBLOCK flags of a POSIX descriptor from `fdflags`.
/// Windows keeps them in the descriptor entry, so nothing is done there.
pub fn setHostFdflags(h: Handle, fdflags: u16) i32 {
    if (!is_posix) return 0;
    const cur = fcntl(h, posix.F.GETFL, 0);
    if (posix.errno(cur) != .SUCCESS) return fromPosix(posix.errno(cur));
    var o: posix.O = @bitCast(fcntlBits(cur));
    o.APPEND = (fdflags & wasi.FDFLAGS_APPEND) != 0;
    o.NONBLOCK = (fdflags & wasi.FDFLAGS_NONBLOCK) != 0;
    return fromPosix(posix.errno(fcntl(h, posix.F.SETFL, @bitCast(o))));
}

const FcntlResult = if (builtin.link_libc) c_int else usize;

fn fcntl(h: Handle, cmd: i32, arg: u32) FcntlResult {
    if (builtin.link_libc) return std.c.fcntl(h, cmd, @as(c_int, @bitCast(arg)));
    return std.os.linux.fcntl(h, cmd, arg);
}

fn fcntlBits(rc: anytype) u32 {
    return @truncate(@as(u64, @bitCast(@as(i64, @intCast(rc)))));
}

/// Flushes a directory; Windows needs no flush of directory entries.
pub fn syncDir(h: Handle) i32 {
    if (!is_posix) return 0;
    return fromPosix(posix.errno(posix.system.fsync(h)));
}

/// The WASI errno for an error of the standard library's file functions;
/// one that is not listed is `inval`.
pub fn fromStdError(err: anyerror) i32 {
    return switch (err) {
        error.FileNotFound => code(.noent),
        error.PathAlreadyExists => code(.exist),
        error.AccessDenied, error.PermissionDenied => code(.acces),
        error.IsDir => code(.isdir),
        error.NotDir => code(.notdir),
        error.DirNotEmpty => code(.notempty),
        error.SymLinkLoop => code(.loop),
        error.NameTooLong => code(.nametoolong),
        error.BadPathName => code(.inval),
        error.NoSpaceLeft => code(.nospc),
        error.DiskQuota => code(.dquot),
        error.ReadOnlyFileSystem => code(.rofs),
        error.FileBusy => code(.busy),
        error.LinkQuotaExceeded => code(.mlink),
        error.CrossDevice => code(.xdev),
        error.OperationUnsupported => code(.notsup),
        error.SystemResources => code(.nomem),
        error.NoDevice => code(.nodev),
        error.NotLink => code(.inval),
        error.FileSystem, error.AntivirusInterference => code(.io),
        error.NetworkNotFound => code(.noent),
        error.UnsupportedReparsePointType => code(.notsup),
        error.PipeBusy, error.DeviceBusy => code(.busy),
        error.FileLocksUnsupported => code(.notsup),
        error.FileTooBig => code(.fbig),
        error.WouldBlock => code(.again),
        error.ProcessFdQuotaExceeded => code(.mfile),
        error.SystemFdQuotaExceeded => code(.nfile),
        else => code(.inval),
    };
}

pub fn filetypeFromKind(kind: std.Io.File.Kind) wasi.Filetype {
    return switch (kind) {
        .block_device => .block_device,
        .character_device => .character_device,
        .directory => .directory,
        .named_pipe, .unix_domain_socket => .socket_stream,
        .sym_link => .symbolic_link,
        .file => .regular_file,
        else => .unknown,
    };
}

/// Fills a guest buffer with Preview 1 `dirent` records, a 24-byte header
/// and the name without NUL. The last record is cut off where the buffer
/// ends, which tells `wasi-libc` that more may follow.
pub const DirentWriter = struct {
    buf: []u8,
    used: usize = 0,

    /// False when the buffer is full.
    pub fn put(w: *DirentWriter, next: u64, ino: u64, filetype: wasi.Filetype, name: []const u8) bool {
        var hdr: [24]u8 = @splat(0);
        std.mem.writeInt(u64, hdr[0..8], next, .little);
        std.mem.writeInt(u64, hdr[8..16], ino, .little);
        std.mem.writeInt(u32, hdr[16..20], @intCast(name.len), .little);
        hdr[20] = @backingInt(filetype);
        return w.append(&hdr) and w.append(name);
    }

    fn append(w: *DirentWriter, bytes: []const u8) bool {
        const n = @min(w.buf.len - w.used, bytes.len);
        @memcpy(w.buf[w.used..][0..n], bytes[0..n]);
        w.used += n;
        return n == bytes.len and w.used < w.buf.len;
    }
};

/// Linux: the entries of `dir` from the kernel's position `cookie`, with
/// the kernel's positions as cookies.
pub fn readdirLinux(io: std.Io, dir: std.Io.Dir, cookie: u64, w: *DirentWriter) i32 {
    const linux = std.os.linux;
    // A directory handle of its own, so that concurrent calls on the same
    // guest descriptor cannot move each other's position.
    var own = dir.openDir(io, ".", .{ .iterate = true }) catch |err| return fromStdError(err);
    defer own.close(io);
    const lrc = linux.lseek(own.handle, @bitCast(cookie), linux.SEEK.SET);
    if (linux.errno(lrc) != .SUCCESS) return fromPosix(linux.errno(lrc));

    var staging: [4096]u8 = undefined;
    while (true) {
        const grc = linux.getdents64(own.handle, &staging, staging.len);
        if (linux.errno(grc) != .SUCCESS) return fromPosix(linux.errno(grc));
        if (grc == 0) return 0;
        var pos: usize = 0;
        while (pos < grc) {
            // linux_dirent64: u64 d_ino, s64 d_off, u16 d_reclen, u8 d_type, char d_name[].
            const ino = std.mem.readInt(u64, staging[pos..][0..8], .little);
            const off = std.mem.readInt(u64, staging[pos + 8 ..][0..8], .little);
            const reclen = std.mem.readInt(u16, staging[pos + 16 ..][0..2], .little);
            const name = std.mem.sliceTo(staging[pos + 19 .. pos + reclen], 0);
            if (!w.put(off, ino, filetypeFromDt(staging[pos + 18]), name)) return 0;
            pos += reclen;
        }
    }
}

fn filetypeFromDt(dt: u8) wasi.Filetype {
    const DT = std.os.linux.DT;
    return switch (dt) {
        DT.REG => .regular_file,
        DT.DIR => .directory,
        DT.CHR => .character_device,
        DT.BLK => .block_device,
        DT.LNK => .symbolic_link,
        DT.SOCK => .socket_stream,
        else => .unknown,
    };
}

/// macOS and Windows, as Wasmtime: `.` and `..` first, then the entries in
/// the order of the system, with the number of entries before the next one
/// as cookie. Windows lists no file numbers, so each entry is looked up.
pub fn readdirPortable(io: std.Io, dir: std.Io.Dir, cookie: u64, w: *DirentWriter) i32 {
    const dir_ino: u64 = if (dir.stat(io)) |st| inode(st.inode) else |err| return fromStdError(err);
    var index: u64 = 0;
    for ([_][]const u8{ ".", ".." }) |name| {
        if (index >= cookie and !w.put(index + 1, dir_ino, .directory, name)) return 0;
        index += 1;
    }
    var own = dir.openDir(io, ".", .{ .iterate = true }) catch |err| return fromStdError(err);
    defer own.close(io);
    var it = own.iterate();
    while (it.next(io) catch |err| return fromStdError(err)) |entry| : (index += 1) {
        if (index < cookie) continue;
        var ino = inode(entry.inode);
        if (is_windows) {
            ino = if (own.statFile(io, entry.name, .{ .follow_symlinks = false })) |st| inode(st.inode) else |_| 0;
        }
        if (!w.put(index + 1, ino, filetypeFromKind(entry.kind), entry.name)) return 0;
    }
    return 0;
}

pub fn inode(x: anytype) u64 {
    if (@typeInfo(@TypeOf(x)).int.signedness == .signed) return @bitCast(@as(i64, @truncate(x)));
    return @truncate(x);
}

/// Whether a standard stream is a terminal.
pub fn isTerminal(io: std.Io, h: Handle) bool {
    if (native_os == .linux) {
        const linux = std.os.linux;
        var termios: linux.termios = undefined;
        return linux.errno(linux.tcgetattr(h, &termios)) == .SUCCESS;
    }
    const file: std.Io.File = .{ .handle = h, .flags = .{ .nonblocking = false } };
    return file.isTty(io) catch false;
}

test {
    _ = @import("file_ops_test.zig");
}
