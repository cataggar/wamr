const std = @import("std");
const builtin = @import("builtin");
const config = @import("config");
const wasi = @import("wasi.zig");
const wasi_core = @import("wasi_core.zig");
const io_wait = @import("io_wait.zig");
const windows_poll = @import("../platform/windows_poll.zig");
const file_ops = @import("file_ops.zig");

pub const FdIoOp = enum { read, write };

pub const IoError = error{
    AccessDenied,
    BadFd,
    BrokenPipe,
    ConnectionResetByPeer,
    DiskQuota,
    FileTooBig,
    IoError,
    NoSpaceLeft,
    Terminated,
    WouldBlock,
};

pub const max_host_io: usize = 0x7fff_f000;
/// The most a pipe takes in one write without blocking once poll(2) reports
/// room (`PIPE_BUF`).
pub const max_nonblocking_write: usize = switch (builtin.os.tag) {
    .linux => 4096,
    .macos, .ios, .tvos, .watchos, .visionos, .freebsd, .netbsd, .openbsd, .dragonfly => 512,
    else => 512,
};

const has_sigpipe = switch (builtin.os.tag) {
    .windows, .wasi => false,
    else => true,
};

const PortableSignals = if (builtin.os.tag == .linux) struct {
    fn sigpending(set: *std.posix.sigset_t) c_int {
        const linux = std.os.linux;
        const rc = linux.syscall2(
            .rt_sigpending,
            @intFromPtr(set),
            linux.NSIG / 8,
        );
        return if (linux.errno(rc) == .SUCCESS) 0 else -1;
    }

    fn sigwait(set: *const std.posix.sigset_t, signal: *c_int) c_int {
        const linux = std.os.linux;
        while (true) {
            const rc = linux.syscall4(
                .rt_sigtimedwait,
                @intFromPtr(set),
                0,
                0,
                linux.NSIG / 8,
            );
            switch (linux.errno(rc)) {
                .SUCCESS => {
                    signal.* = @intCast(rc);
                    return 0;
                },
                .INTR => continue,
                else => return -1,
            }
        }
    }
} else if (has_sigpipe) struct {
    extern "c" fn sigpending(set: *std.posix.sigset_t) c_int;
    extern "c" fn sigwait(set: *const std.posix.sigset_t, sig: *c_int) c_int;
} else struct {};

const SigpipeTestMutex = struct {
    state: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),

    pub fn lock(self: *SigpipeTestMutex) void {
        while (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null)
            std.atomic.spinLoopHint();
    }

    pub fn unlock(self: *SigpipeTestMutex) void {
        self.state.store(0, .release);
    }
};

pub const sigpipe_test_state = if (builtin.is_test) struct {
    pub var mutex: SigpipeTestMutex = .{};
} else struct {};

/// Process-wide SIGPIPE disposition cached by the first call. Embedders must
/// install their final SIGPIPE action before using WASI; changes made later are
/// deliberately not observed so ordinary writes do not need a sigaction call.
var sigpipe_disposition: std.atomic.Value(u8) = .init(0);

pub fn sigpipeHasDefaultAction() bool {
    if (comptime !has_sigpipe) return false;
    const cached = sigpipe_disposition.load(.acquire);
    if (cached != 0) return cached == 1;

    const is_default = if (comptime builtin.os.tag == .linux) blk: {
        var action: std.os.linux.Sigaction = undefined;
        const rc = std.os.linux.sigaction(.PIPE, null, &action);
        if (std.os.linux.errno(rc) != .SUCCESS) break :blk true;
        break :blk action.handler.handler == std.os.linux.SIG.DFL;
    } else blk: {
        var action: std.posix.Sigaction = undefined;
        std.posix.sigaction(std.posix.SIG.PIPE, null, &action);
        break :blk action.handler.handler == std.posix.SIG.DFL;
    };
    sigpipe_disposition.store(if (is_default) 1 else 2, .release);
    return is_default;
}

pub fn resetSigpipeDispositionForTesting() void {
    if (comptime builtin.is_test)
        sigpipe_disposition.store(0, .release);
}

pub const LinuxSigpipeOperation = union(enum) {
    write: struct {
        fd: std.posix.fd_t,
        data: []const u8,
    },
    /// `pwritev2(RWF_NOWAIT)`: does not wait, whatever O_NONBLOCK says.
    write_nowait: struct {
        fd: std.posix.fd_t,
        data: []const u8,
    },
    splice: struct {
        in_fd: std.posix.fd_t,
        in_offset_arg: usize,
        out_fd: std.posix.fd_t,
        out_offset_arg: usize,
        len: usize,
        flags: usize,
    },

    fn run(self: LinuxSigpipeOperation) usize {
        const linux = std.os.linux;
        return switch (self) {
            .write => |op| linux.write(op.fd, op.data.ptr, op.data.len),
            .write_nowait => |op| nowait: {
                const iov = [1]std.posix.iovec_const{.{ .base = op.data.ptr, .len = op.data.len }};
                break :nowait linux.pwritev2(op.fd, &iov, 1, -1, linux.RWF.NOWAIT);
            },
            .splice => |op| linux.syscall6(
                .splice,
                @as(usize, @bitCast(@as(isize, op.in_fd))),
                op.in_offset_arg,
                @as(usize, @bitCast(@as(isize, op.out_fd))),
                op.out_offset_arg,
                op.len,
                op.flags,
            ),
        };
    }
};

pub fn linuxSigpipeOperation(operation: LinuxSigpipeOperation, suppress_sigpipe: bool) usize {
    if (!suppress_sigpipe) return operation.run();
    const linux = std.os.linux;
    var pipe_set = linux.sigemptyset();
    linux.sigaddset(&pipe_set, .PIPE);

    var old_mask: linux.sigset_t = undefined;
    const block_rc = linux.sigprocmask(linux.SIG.BLOCK, &pipe_set, &old_mask);
    if (linux.errno(block_rc) != .SUCCESS) return block_rc;

    var pending_before = linux.sigemptyset();
    const pending_rc = linux.syscall2(
        .rt_sigpending,
        @intFromPtr(&pending_before),
        linux.NSIG / 8,
    );
    if (linux.errno(pending_rc) != .SUCCESS) {
        _ = linux.sigprocmask(linux.SIG.SETMASK, &old_mask, null);
        return pending_rc;
    }
    const pipe_was_pending = linux.sigismember(&pending_before, .PIPE);
    const rc = operation.run();

    if (linux.errno(rc) == .PIPE and !pipe_was_pending) {
        const zero_timeout: linux.timespec = .{ .sec = 0, .nsec = 0 };
        while (true) {
            const wait_rc = linux.syscall4(
                .rt_sigtimedwait,
                @intFromPtr(&pipe_set),
                0,
                @intFromPtr(&zero_timeout),
                linux.NSIG / 8,
            );
            if (linux.errno(wait_rc) != .INTR) break;
        }
    }

    _ = linux.sigprocmask(linux.SIG.SETMASK, &old_mask, null);
    return rc;
}

/// Portable SIGPIPE masking for macOS and the BSDs. macOS generates SIGPIPE
/// for the process, not specifically this thread, so another thread can still
/// receive it. Only call sigwait after confirming that a new signal is pending;
/// an ignored or concurrently consumed signal must never leave this thread
/// blocked in sigwait.
fn portableWriteNoSigpipe(fd: std.posix.fd_t, data: []const u8) isize {
    var pipe_set = std.posix.sigemptyset();
    std.posix.sigaddset(&pipe_set, std.posix.SIG.PIPE);
    var old_mask: std.posix.sigset_t = undefined;
    std.posix.sigprocmask(std.posix.SIG.BLOCK, &pipe_set, &old_mask);

    var pending_before: std.posix.sigset_t = undefined;
    const pending_ok = PortableSignals.sigpending(&pending_before) == 0;
    const pipe_was_pending = pending_ok and
        std.posix.sigismember(&pending_before, std.posix.SIG.PIPE);
    const rc: isize = if (comptime builtin.os.tag == .linux)
        @bitCast(std.posix.system.write(fd, data.ptr, data.len))
    else
        std.posix.system.write(fd, data.ptr, data.len);

    if (std.posix.errno(rc) == .PIPE and !pipe_was_pending) {
        var pending_after: std.posix.sigset_t = undefined;
        const pipe_is_pending = PortableSignals.sigpending(&pending_after) == 0 and
            std.posix.sigismember(&pending_after, std.posix.SIG.PIPE);
        if (pipe_is_pending) {
            var signal: c_int = 0;
            _ = PortableSignals.sigwait(&pipe_set, &signal);
        }
    }
    std.posix.sigprocmask(std.posix.SIG.SETMASK, &old_mask, null);
    return rc;
}

fn mapPosixError(err: std.posix.E) IoError {
    return switch (err) {
        .AGAIN => error.WouldBlock,
        .BADF => error.BadFd,
        .PIPE => error.BrokenPipe,
        .ACCES, .PERM => error.AccessDenied,
        .NOSPC => error.NoSpaceLeft,
        .CONNRESET => error.ConnectionResetByPeer,
        .DQUOT => error.DiskQuota,
        .FBIG => error.FileTooBig,
        else => error.IoError,
    };
}

pub fn writeHost(
    io: std.Io,
    fd: std.posix.fd_t,
    data: []const u8,
    suppress_sigpipe: bool,
) IoError!usize {
    if (data.len == 0) return 0;
    const offered = data[0..@min(data.len, max_host_io)];
    if (comptime builtin.os.tag == .windows) {
        const file: std.Io.File = .{ .handle = fd, .flags = .{ .nonblocking = false } };
        return file.writeStreaming(io, &.{}, &.{offered}, 1) catch |err| switch (err) {
            error.WouldBlock => error.WouldBlock,
            error.BrokenPipe, error.NotOpenForWriting => error.BrokenPipe,
            error.AccessDenied => error.AccessDenied,
            error.NoSpaceLeft => error.NoSpaceLeft,
            else => error.IoError,
        };
    }
    while (true) {
        const rc = if (comptime builtin.os.tag == .linux)
            linuxSigpipeOperation(.{ .write = .{ .fd = fd, .data = offered } }, suppress_sigpipe)
        else if (has_sigpipe and suppress_sigpipe)
            portableWriteNoSigpipe(fd, offered)
        else
            std.posix.system.write(fd, offered.ptr, offered.len);
        const err = std.posix.errno(rc);
        if (err == .SUCCESS) return @intCast(rc);
        if (err == .INTR) continue;
        return mapPosixError(err);
    }
}

/// A write that does not wait, whatever the O_NONBLOCK flag of the open
/// file, which other processes may share: Linux `pwritev2(RWF_NOWAIT)`
/// takes as much as fits now. Null where the system, the kernel or the
/// descriptor cannot do that.
pub fn writeHostNoWait(fd: std.posix.fd_t, data: []const u8, suppress_sigpipe: bool) ?IoError!usize {
    if (comptime builtin.os.tag != .linux) return null;
    if (data.len == 0) return 0;
    const offered = data[0..@min(data.len, max_host_io)];
    while (true) {
        const rc = linuxSigpipeOperation(.{ .write_nowait = .{ .fd = fd, .data = offered } }, suppress_sigpipe);
        switch (std.os.linux.errno(rc)) {
            .SUCCESS => return @as(usize, @intCast(rc)),
            .INTR => continue,
            .OPNOTSUPP, .NOSYS, .INVAL => return null,
            else => |err| return mapPosixError(err),
        }
    }
}

/// Windows has no append mode on a handle: a descriptor in append mode
/// writes at the end of the file each time.
fn writeWindowsFile(io: std.Io, fd: std.posix.fd_t, data: []const u8, append: bool) IoError!usize {
    if (!append) return writeHost(io, fd, data, false);
    if (data.len == 0) return 0;
    return switch (file_ops.appendWindows(fd, data)) {
        .n => |n| n,
        .err => |e| switch (@as(wasi.Errno, @fromBackingInt(@intCast(e)))) {
            .badf => error.BadFd,
            .nospc => error.NoSpaceLeft,
            .acces => error.AccessDenied,
            .pipe => error.BrokenPipe,
            else => error.IoError,
        },
    };
}

fn rawRead(io: std.Io, fd: std.posix.fd_t, data: []u8) IoError!usize {
    if (data.len == 0) return 0;
    const offered = data[0..@min(data.len, max_host_io)];
    if (comptime builtin.os.tag == .windows) {
        const file: std.Io.File = .{ .handle = fd, .flags = .{ .nonblocking = false } };
        return file.readStreaming(io, &.{offered}) catch |err| switch (err) {
            error.EndOfStream => 0,
            error.WouldBlock => error.WouldBlock,
            error.NotOpenForReading => error.BadFd,
            error.AccessDenied => error.AccessDenied,
            else => error.IoError,
        };
    }
    while (true) {
        const rc = std.posix.system.read(fd, offered.ptr, offered.len);
        const err = std.posix.errno(rc);
        if (err == .SUCCESS) return @intCast(rc);
        if (err == .INTR) continue;
        return mapPosixError(err);
    }
}

fn hostFd(entry: wasi.FdEntrySnapshot) ?std.posix.fd_t {
    if (entry.host_fd) |fd| return fd;
    return switch (entry.kind) {
        .stdin => std.Io.File.stdin().handle,
        .stdout => std.Io.File.stdout().handle,
        .stderr => std.Io.File.stderr().handle,
        else => null,
    };
}

fn waitPosix(
    ctx: *wasi.WasiCtx,
    fd: std.posix.fd_t,
    events: i16,
    timeout_ms: i32,
) IoError!void {
    var fds = [_]std.posix.pollfd{.{
        .fd = fd,
        .events = events,
        .revents = 0,
    }};
    return switch (io_wait.waitForReadiness(ctx, &fds, timeout_ms)) {
        .ready => {},
        .timed_out => error.WouldBlock,
        .terminated => error.Terminated,
        .failed => error.IoError,
    };
}

fn waitWindowsRead(
    ctx: *wasi.WasiCtx,
    fd: std.posix.fd_t,
    timeout_ms: i32,
) IoError!void {
    var inputs = [_]windows_poll.ReadInput{.{ .handle = fd }};
    switch (io_wait.waitForWindowsReadiness(ctx, &inputs, timeout_ms)) {
        .timed_out => return error.WouldBlock,
        .terminated => return error.Terminated,
        .failed => return error.IoError,
        .ready => {},
    }
    return switch (inputs[0].status) {
        .ready, .hangup => {},
        .pending => error.WouldBlock,
        .bad_handle => error.BadFd,
        .io_error => error.IoError,
    };
}

fn writeStandard(
    ctx: *wasi.WasiCtx,
    entry: wasi.FdEntrySnapshot,
    data: []const u8,
) IoError!usize {
    if ((entry.rights_base & wasi.RIGHTS_FD_WRITE) == 0) return error.BadFd;
    if (data.len == 0) return 0;
    const fd = hostFd(entry) orelse return error.BadFd;
    const nonblocking = (entry.fdflags & wasi.FDFLAGS_NONBLOCK) != 0;
    const suppress_sigpipe = entry.stdio_needs_poll and sigpipeHasDefaultAction();
    if (nonblocking) {
        if (entry.stdio_needs_poll) {
            if (comptime builtin.os.tag == .windows) return error.WouldBlock;
            try waitPosix(ctx, fd, std.posix.POLL.OUT, 0);
        }
        const offered = if (entry.stdio_needs_poll)
            data[0..@min(data.len, max_nonblocking_write)]
        else
            data;
        return writeHost(ctx.io, fd, offered, suppress_sigpipe);
    }

    // A deadline or the end of a thread group can only stop a blocking write
    // between system calls. With one armed, a write into a pipe, socket or
    // terminal must not wait in write(2): it takes what fits now, or waits
    // for room in slices, as a read does, and then offers no more than
    // poll(2) promises to take.
    const interruptible = entry.stdio_needs_poll and
        (config.lib_wasi_threads or ctx.sandbox_cancel_flag != null);
    var no_wait = true;
    var total: usize = 0;
    while (total < data.len) {
        const rest = data[total..];
        const written: IoError!usize = attempt: {
            if (comptime builtin.os.tag != .windows) {
                if (interruptible) {
                    if (no_wait) {
                        if (writeHostNoWait(fd, rest, suppress_sigpipe)) |result| break :attempt result;
                        no_wait = false;
                    }
                    waitPosix(ctx, fd, std.posix.POLL.OUT, -1) catch |wait_err| {
                        if (wait_err == error.Terminated or total == 0) return wait_err;
                        return total;
                    };
                    break :attempt writeHost(ctx.io, fd, rest[0..@min(rest.len, max_nonblocking_write)], suppress_sigpipe);
                }
            }
            break :attempt writeHost(ctx.io, fd, rest, suppress_sigpipe);
        };
        const n = written catch |err| {
            if (err == error.Terminated) return err;
            if (err == error.WouldBlock and comptime builtin.os.tag != .windows) {
                waitPosix(ctx, fd, std.posix.POLL.OUT, -1) catch |wait_err| {
                    if (wait_err == error.Terminated) return wait_err;
                    if (total != 0) return total;
                    return wait_err;
                };
                continue;
            }
            if (total != 0) return total;
            return err;
        };
        if (n == 0) {
            if (total != 0) return total;
            return error.IoError;
        }
        total += n;
    }
    return total;
}

fn readStandard(
    ctx: *wasi.WasiCtx,
    entry: wasi.FdEntrySnapshot,
    data: []u8,
) IoError!usize {
    if ((entry.rights_base & wasi.RIGHTS_FD_READ) == 0) return error.BadFd;
    if (data.len == 0) return 0;
    const fd = hostFd(entry) orelse return error.BadFd;
    const nonblocking = (entry.fdflags & wasi.FDFLAGS_NONBLOCK) != 0;
    if (comptime builtin.os.tag == .windows) {
        if (!nonblocking and config.lib_wasi_threads and ctx.sandbox_cancel_flag == null) {
            if (io_wait.activeWindowsCancelHandle(ctx)) |cancel_handle| {
                const offered = data[0..@min(data.len, max_host_io)];
                return windows_poll.readCancellable(
                    ctx.allocator,
                    cancel_handle,
                    fd,
                    offered,
                ) catch |err| switch (err) {
                    error.Cancelled => error.Terminated,
                    error.BadHandle => error.BadFd,
                    error.WouldBlock => error.WouldBlock,
                    else => error.IoError,
                };
            }
        }
    }
    while (true) {
        if (comptime builtin.os.tag == .windows) {
            if (nonblocking or config.lib_wasi_threads or ctx.sandbox_cancel_flag != null)
                try waitWindowsRead(ctx, fd, if (nonblocking) 0 else -1);
        } else if (nonblocking or config.lib_wasi_threads or ctx.sandbox_cancel_flag != null) {
            try waitPosix(ctx, fd, std.posix.POLL.IN, if (nonblocking) 0 else -1);
        }
        return rawRead(ctx.io, fd, data) catch |err| {
            if (err != error.WouldBlock or nonblocking) return err;
            if (comptime builtin.os.tag == .windows)
                try waitWindowsRead(ctx, fd, -1)
            else
                try waitPosix(ctx, fd, std.posix.POLL.IN, -1);
            continue;
        };
    }
}

pub fn doWrite(
    ctx: *wasi.WasiCtx,
    lease: *wasi.FdTable.Lease,
    data: []const u8,
) IoError!usize {
    const entry = lease.snapshot();
    return switch (entry.kind) {
        .stdout, .stderr => writeStandard(ctx, entry, data),
        .regular_file => blk: {
            if ((entry.rights_base & wasi.RIGHTS_FD_WRITE) == 0) return error.BadFd;
            const fd = entry.host_fd orelse return error.BadFd;
            const n = if (comptime builtin.os.tag == .windows)
                try writeWindowsFile(ctx.io, fd, data, (entry.fdflags & wasi.FDFLAGS_APPEND) != 0)
            else
                try writeHost(ctx.io, fd, data, false);
            if (wasi.hostFilePosition(fd)) |position|
                lease.setPosition(position)
            else
                lease.advancePosition(n);
            break :blk n;
        },
        else => error.BadFd,
    };
}

pub fn doRead(
    ctx: *wasi.WasiCtx,
    lease: *wasi.FdTable.Lease,
    data: []u8,
) IoError!usize {
    const entry = lease.snapshot();
    return switch (entry.kind) {
        .stdin => readStandard(ctx, entry, data),
        .regular_file => blk: {
            if ((entry.rights_base & wasi.RIGHTS_FD_READ) == 0) return error.BadFd;
            const fd = entry.host_fd orelse return error.BadFd;
            const n = try rawRead(ctx.io, fd, data);
            if (wasi.hostFilePosition(fd)) |position|
                lease.setPosition(position)
            else
                lease.advancePosition(n);
            break :blk n;
        },
        else => error.BadFd,
    };
}

fn errnoValue(err: IoError) i32 {
    return switch (err) {
        error.WouldBlock => @intCast(@backingInt(wasi.Errno.again)),
        error.BrokenPipe => @intCast(@backingInt(wasi.Errno.pipe)),
        error.BadFd => wasi_core.WASI_EBADF,
        error.AccessDenied => @intCast(@backingInt(wasi.Errno.acces)),
        error.NoSpaceLeft => @intCast(@backingInt(wasi.Errno.nospc)),
        error.ConnectionResetByPeer => @intCast(@backingInt(wasi.Errno.connreset)),
        error.DiskQuota => @intCast(@backingInt(wasi.Errno.dquot)),
        error.FileTooBig => @intCast(@backingInt(wasi.Errno.fbig)),
        error.Terminated => -1,
        error.IoError => @intCast(@backingInt(wasi.Errno.io)),
    };
}

pub fn pollNbytes(fd: std.posix.fd_t, want_write: bool, hangup: bool) u64 {
    if (want_write) return if (hangup) 0 else 1;
    if (comptime builtin.os.tag == .linux) {
        var available: c_int = 0;
        const rc = std.os.linux.ioctl(
            fd,
            std.os.linux.T.FIONREAD,
            @intFromPtr(&available),
        );
        if (std.os.linux.errno(rc) == .SUCCESS and available >= 0)
            return @intCast(available);
    }
    return if (hangup) 0 else 1;
}

pub fn ctxFdIoCore(
    ctx: *wasi.WasiCtx,
    mem: []u8,
    fd: i32,
    iovs_ptr: u32,
    iovs_len: u32,
    nresult_ptr: u32,
    op: FdIoOp,
) i32 {
    if (fd < 0) return wasi_core.WASI_EBADF;
    var lease = ctx.fd_table.acquire(@intCast(fd)) orelse return wasi_core.WASI_EBADF;
    defer lease.release();
    // Fail before anything moves if the list is invalid from the start. The
    // elements are checked again below, because reading into one buffer can
    // change the rest of the list.
    if (!wasi_core.inMemory(mem, nresult_ptr, 4)) return wasi_core.WASI_EINVAL;
    for (0..iovs_len) |i|
        _ = wasi_core.readIovec(mem, iovs_ptr, @intCast(i)) orelse return wasi_core.WASI_EINVAL;

    var total: u32 = 0;
    for (0..iovs_len) |i| {
        const iov = wasi_core.readIovec(mem, iovs_ptr, @intCast(i)) orelse {
            if (total != 0) break;
            return wasi_core.WASI_EINVAL;
        };
        if (iov.len > std.math.maxInt(u32) - total) break;
        const slice = mem[iov.ptr..][0..iov.len];
        const n = switch (op) {
            .write => doWrite(ctx, &lease, slice),
            .read => doRead(ctx, &lease, slice),
        } catch |err| {
            if (err == error.Terminated) return errnoValue(err);
            if (total != 0) break;
            return errnoValue(err);
        };
        total += @intCast(n);
        if (n < slice.len) break;
    }

    if (!wasi_core.memWriteU32(mem, nresult_ptr, total)) return wasi_core.WASI_EINVAL;
    return wasi_core.WASI_ESUCCESS;
}

test "Linux write converts SIGPIPE to EPIPE" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const linux = std.os.linux;
    sigpipe_test_state.mutex.lock();
    defer sigpipe_test_state.mutex.unlock();
    var fds: [2]i32 = undefined;
    if (linux.errno(linux.pipe2(&fds, .{})) != .SUCCESS) return error.SkipZigTest;
    _ = linux.close(fds[0]);
    defer _ = linux.close(fds[1]);
    var default_action: linux.Sigaction = .{
        .handler = .{ .handler = linux.SIG.DFL },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    var old_action: linux.Sigaction = undefined;
    std.posix.sigaction(linux.SIG.PIPE, &default_action, &old_action);
    defer {
        std.posix.sigaction(linux.SIG.PIPE, &old_action, null);
        resetSigpipeDispositionForTesting();
    }
    resetSigpipeDispositionForTesting();
    try std.testing.expectError(
        error.BrokenPipe,
        writeHost(std.testing.io, fds[1], "x", sigpipeHasDefaultAction()),
    );
}

test "portable write with ignored SIGPIPE never waits" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const linux = std.os.linux;
    sigpipe_test_state.mutex.lock();
    defer sigpipe_test_state.mutex.unlock();
    var fds: [2]i32 = undefined;
    if (linux.errno(linux.pipe2(&fds, .{})) != .SUCCESS) return error.SkipZigTest;
    _ = linux.close(fds[0]);
    defer _ = linux.close(fds[1]);
    var ignored: linux.Sigaction = .{
        .handler = .{ .handler = linux.SIG.IGN },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    var old_action: linux.Sigaction = undefined;
    std.posix.sigaction(linux.SIG.PIPE, &ignored, &old_action);
    defer std.posix.sigaction(linux.SIG.PIPE, &old_action, null);

    try std.testing.expectEqual(
        linux.E.PIPE,
        std.posix.errno(portableWriteNoSigpipe(fds[1], "x")),
    );
}

test "blocking fd_write completes a nonblocking host pipe" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const linux = std.os.linux;
    var fds: [2]i32 = undefined;
    if (linux.errno(linux.pipe2(&fds, .{ .NONBLOCK = true })) != .SUCCESS)
        return error.SkipZigTest;
    defer _ = linux.close(fds[0]);
    defer _ = linux.close(fds[1]);

    const Reader = struct {
        const target = 1024 * 1024;
        fd: i32,
        total: usize = 0,
        failed: bool = false,

        fn run(self: *@This()) void {
            var buf: [4096]u8 = undefined;
            while (self.total < target) {
                const rc = linux.read(self.fd, &buf, buf.len);
                switch (linux.errno(rc)) {
                    .SUCCESS => {
                        if (rc == 0) return;
                        self.total += @intCast(rc);
                    },
                    .INTR, .AGAIN => {},
                    else => {
                        self.failed = true;
                        return;
                    },
                }
                _ = linux.nanosleep(&.{ .sec = 0, .nsec = std.time.ns_per_ms }, null);
            }
        }
    };
    var reader = Reader{ .fd = fds[0] };
    const thread = try std.Thread.spawn(.{}, Reader.run, .{&reader});
    var joined = false;
    defer if (!joined) {
        _ = linux.close(fds[1]);
        thread.join();
    };

    const ctx = try wasi.WasiCtx.init(std.testing.allocator, std.testing.io);
    defer ctx.deinit();
    try ctx.fd_table.insert(1, .{ .kind = .stdout, .host_fd = fds[1] });
    const mem = try std.testing.allocator.alloc(u8, 16 + Reader.target);
    defer std.testing.allocator.free(mem);
    @memset(mem, 0);
    @memset(mem[16..], 120);
    _ = wasi_core.memWriteU32(mem, 0, 16);
    _ = wasi_core.memWriteU32(mem, 4, Reader.target);

    try std.testing.expectEqual(
        wasi_core.WASI_ESUCCESS,
        ctxFdIoCore(ctx, mem, 1, 0, 1, 8, .write),
    );
    thread.join();
    joined = true;
    try std.testing.expectEqual(
        @as(u32, Reader.target),
        wasi_core.memReadU32(mem, 8).?,
    );
    try std.testing.expect(!reader.failed);
    try std.testing.expectEqual(@as(usize, Reader.target), reader.total);
}

test "blocking fd_write into a pipe nobody reads ends when the sandbox is cancelled" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const linux = std.os.linux;
    sigpipe_test_state.mutex.lock();
    defer sigpipe_test_state.mutex.unlock();
    resetSigpipeDispositionForTesting();
    var fds: [2]i32 = undefined;
    if (linux.errno(linux.pipe2(&fds, .{})) != .SUCCESS)
        return error.SkipZigTest;
    defer _ = linux.close(fds[1]);
    var reader_open = true;
    defer if (reader_open) {
        _ = linux.close(fds[0]);
    };

    const ctx = try wasi.WasiCtx.init(std.testing.allocator, std.testing.io);
    defer ctx.deinit();
    try ctx.fd_table.insert(1, .{ .kind = .stdout, .host_fd = fds[1] });
    var cancelled = std.atomic.Value(u32).init(0);
    ctx.setSandboxCancelFlag(&cancelled);
    const mem = try std.testing.allocator.alloc(u8, 16 + (1 << 20));
    defer std.testing.allocator.free(mem);
    @memset(mem, 'x');
    _ = wasi_core.memWriteU32(mem, 0, 16);
    _ = wasi_core.memWriteU32(mem, 4, 1 << 20);

    const Writer = struct {
        ctx: *wasi.WasiCtx,
        mem: []u8,
        result: i32 = 0,
        done: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            self.result = ctxFdIoCore(self.ctx, self.mem, 1, 0, 1, 8, .write);
            self.done.store(true, .release);
        }
    };
    var writer = Writer{ .ctx = ctx, .mem = mem };
    const thread = try std.Thread.spawn(.{}, Writer.run, .{&writer});
    _ = linux.nanosleep(&.{ .sec = 0, .nsec = 50 * std.time.ns_per_ms }, null);
    cancelled.store(1, .release);
    var waited_ms: usize = 0;
    while (!writer.done.load(.acquire) and waited_ms < 5000) : (waited_ms += 10)
        _ = linux.nanosleep(&.{ .sec = 0, .nsec = 10 * std.time.ns_per_ms }, null);
    // A write that still waits is released by closing the reader.
    _ = linux.close(fds[0]);
    reader_open = false;
    thread.join();
    try std.testing.expectEqual(errnoValue(error.Terminated), writer.result);
}

test "nonblocking standard regular file write is not polled or capped" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(std.testing.io, "stdout", .{ .read = true });
    defer file.close(std.testing.io);

    const ctx = try wasi.WasiCtx.init(std.testing.allocator, std.testing.io);
    defer ctx.deinit();
    try ctx.fd_table.insert(1, .{
        .kind = .stdout,
        .host_fd = file.handle,
        .stdio_needs_poll = false,
        .fdflags = wasi.FDFLAGS_NONBLOCK,
    });

    var mem: [16 + 8192]u8 = @splat('x');
    _ = wasi_core.memWriteU32(&mem, 0, 16);
    _ = wasi_core.memWriteU32(&mem, 4, 8192);
    try std.testing.expectEqual(
        wasi_core.WASI_ESUCCESS,
        ctxFdIoCore(ctx, &mem, 1, 0, 1, 8, .write),
    );
    try std.testing.expectEqual(@as(u32, 8192), wasi_core.memReadU32(&mem, 8).?);
    try std.testing.expectEqual(@as(u64, 8192), try file.length(std.testing.io));
}

test "zero-length nonblocking standard I/O returns zero" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const linux = std.os.linux;
    var input: [2]i32 = undefined;
    var output: [2]i32 = undefined;
    if (linux.errno(linux.pipe2(&input, .{ .NONBLOCK = true })) != .SUCCESS or
        linux.errno(linux.pipe2(&output, .{ .NONBLOCK = true })) != .SUCCESS)
        return error.SkipZigTest;
    defer _ = linux.close(input[0]);
    defer _ = linux.close(input[1]);
    defer _ = linux.close(output[0]);
    defer _ = linux.close(output[1]);
    var fill: [4096]u8 = @splat('f');
    while (linux.errno(linux.write(output[1], &fill, fill.len)) == .SUCCESS) {}

    const ctx = try wasi.WasiCtx.init(std.testing.allocator, std.testing.io);
    defer ctx.deinit();
    try ctx.fd_table.insert(0, .{
        .kind = .stdin,
        .host_fd = input[0],
        .fdflags = wasi.FDFLAGS_NONBLOCK,
    });
    try ctx.fd_table.insert(1, .{
        .kind = .stdout,
        .host_fd = output[1],
        .fdflags = wasi.FDFLAGS_NONBLOCK,
    });

    var mem: [16]u8 = @splat(0);
    _ = wasi_core.memWriteU32(&mem, 0, 16);
    _ = wasi_core.memWriteU32(&mem, 4, 0);
    inline for (.{ FdIoOp.read, FdIoOp.write }) |op| {
        try std.testing.expectEqual(
            wasi_core.WASI_ESUCCESS,
            ctxFdIoCore(ctx, &mem, if (op == .read) 0 else 1, 0, 1, 8, op),
        );
        try std.testing.expectEqual(@as(u32, 0), wasi_core.memReadU32(&mem, 8).?);
    }
}

test "nonblocking fd_write keeps progress across iovecs" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const linux = std.os.linux;
    var fds: [2]i32 = undefined;
    if (linux.errno(linux.pipe2(&fds, .{ .NONBLOCK = true })) != .SUCCESS)
        return error.SkipZigTest;
    defer _ = linux.close(fds[0]);
    defer _ = linux.close(fds[1]);

    var fill: [4096]u8 = @splat('f');
    while (linux.errno(linux.write(fds[1], &fill, fill.len)) == .SUCCESS) {}
    var drained: [4096]u8 = undefined;
    try std.testing.expectEqual(
        linux.E.SUCCESS,
        linux.errno(linux.read(fds[0], &drained, drained.len)),
    );

    const ctx = try wasi.WasiCtx.init(std.testing.allocator, std.testing.io);
    defer ctx.deinit();
    try ctx.fd_table.insert(1, .{
        .kind = .stdout,
        .host_fd = fds[1],
        .fdflags = wasi.FDFLAGS_NONBLOCK,
    });

    var mem: [16 + 8192]u8 = @splat('x');
    _ = wasi_core.memWriteU32(&mem, 0, 16);
    _ = wasi_core.memWriteU32(&mem, 4, 4096);
    _ = wasi_core.memWriteU32(&mem, 8, 16 + 4096);
    _ = wasi_core.memWriteU32(&mem, 12, 4096);
    try std.testing.expectEqual(
        wasi_core.WASI_ESUCCESS,
        ctxFdIoCore(ctx, &mem, 1, 0, 2, 16 + 8192 - 4, .write),
    );
    try std.testing.expectEqual(
        @as(u32, 4096),
        wasi_core.memReadU32(&mem, 16 + 8192 - 4).?,
    );
}

test "fd_read checks a list of buffers that it overwrites itself" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const linux = std.os.linux;
    // The input replaces the second buffer: outside the memory, or too long.
    for ([_][2]u32{ .{ 0x7000_0000, 16 }, .{ 32, 0xFFFF_FFF0 } }) |replacement| {
        var fds: [2]i32 = undefined;
        if (linux.errno(linux.pipe2(&fds, .{})) != .SUCCESS) return error.SkipZigTest;
        defer _ = linux.close(fds[0]);
        const input = std.mem.asBytes(&replacement) ++ "more input";
        try std.testing.expectEqual(input.len, linux.write(fds[1], input, input.len));
        _ = linux.close(fds[1]);

        const ctx = try wasi.WasiCtx.init(std.testing.allocator, std.testing.io);
        defer ctx.deinit();
        try ctx.fd_table.insert(0, .{ .kind = .stdin, .host_fd = fds[0] });
        var mem: [64]u8 = @splat(0);
        _ = wasi_core.memWriteU32(&mem, 0, 8);
        _ = wasi_core.memWriteU32(&mem, 4, 8);
        _ = wasi_core.memWriteU32(&mem, 8, 32);
        _ = wasi_core.memWriteU32(&mem, 12, 16);
        try std.testing.expectEqual(wasi_core.WASI_ESUCCESS, ctxFdIoCore(ctx, &mem, 0, 0, 2, 16, .read));
        try std.testing.expectEqual(8, wasi_core.memReadU32(&mem, 16).?);
        try std.testing.expect(std.mem.allEqual(u8, mem[20..], 0));
    }
}

test "nonblocking fd_read returns EAGAIN without changing host flags" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const linux = std.os.linux;
    var fds: [2]i32 = undefined;
    if (linux.errno(linux.pipe2(&fds, .{})) != .SUCCESS)
        return error.SkipZigTest;
    defer _ = linux.close(fds[0]);
    defer _ = linux.close(fds[1]);
    const flags_before = linux.fcntl(fds[0], linux.F.GETFL, 0);

    const ctx = try wasi.WasiCtx.init(std.testing.allocator, std.testing.io);
    defer ctx.deinit();
    try ctx.fd_table.insert(0, .{
        .kind = .stdin,
        .host_fd = fds[0],
        .fdflags = wasi.FDFLAGS_NONBLOCK,
    });
    var mem: [32]u8 = @splat(0);
    _ = wasi_core.memWriteU32(&mem, 0, 16);
    _ = wasi_core.memWriteU32(&mem, 4, 1);
    try std.testing.expectEqual(
        @as(i32, @intCast(@backingInt(wasi.Errno.again))),
        ctxFdIoCore(ctx, &mem, 0, 0, 1, 8, .read),
    );
    try std.testing.expectEqual(flags_before, linux.fcntl(fds[0], linux.F.GETFL, 0));
}
