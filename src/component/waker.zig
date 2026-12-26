//! A self-pipe that wakes a thread parked in `poll`.

const std = @import("std");
const builtin = @import("builtin");

/// Cross-platform self-pipe waker (#833). A worker thread that settles a
/// future without owning a pollable fd (outbound HTTP, future-trailers)
/// uses this so the host's `std.posix.poll`-based block/poll loop has a
/// real fd to sleep on: `signal()` writes one byte from the worker and
/// `poll()` on `read_fd` then returns. Exactly one byte is written per
/// fetch (one worker per pipe), and the host never reads the byte — it
/// closes both ends via `deinit()` once the settled future is observed —
/// so the pipe buffer never fills and the blocking `write` never stalls.
///
/// Unsupported on Windows — the host poll path (`waitForBackendEvents`) is
/// already a no-op there, so the pre-existing Windows busy-wait is out of
/// scope for this fix.
pub const Waker = struct {
    read_fd: std.posix.fd_t,
    write_fd: std.posix.fd_t,

    pub fn init() !Waker {
        if (comptime builtin.os.tag == .windows) return error.Unsupported;
        var fds: [2]std.posix.fd_t = undefined;
        switch (std.posix.errno(std.posix.system.pipe(&fds))) {
            .SUCCESS => {},
            else => return error.Unsupported,
        }
        // Best-effort close-on-exec so the pipe ends don't leak into any
        // child the host process spawns (mirrors the socket-create path).
        setCloexec(fds[0]);
        setCloexec(fds[1]);
        return .{ .read_fd = fds[0], .write_fd = fds[1] };
    }

    fn setCloexec(fd: std.posix.fd_t) void {
        if (comptime builtin.os.tag == .windows) return;
        while (true) switch (std.posix.errno(std.posix.system.fcntl(
            fd,
            std.posix.F.SETFD,
            @as(usize, std.posix.FD_CLOEXEC),
        ))) {
            .INTR => continue,
            else => break,
        };
    }

    /// Wake any `poll()` parked on `read_fd`. Called from the worker
    /// thread after `done.store(.release)`.
    pub fn signal(self: Waker) void {
        if (comptime builtin.os.tag == .windows) return;
        const byte = [_]u8{1};
        while (true) switch (std.posix.errno(std.posix.system.write(self.write_fd, &byte, 1))) {
            .INTR => continue,
            else => break,
        };
    }

    pub fn deinit(self: *Waker) void {
        if (comptime builtin.os.tag == .windows) return;
        _ = std.posix.system.close(self.read_fd);
        _ = std.posix.system.close(self.write_fd);
        self.read_fd = -1;
        self.write_fd = -1;
    }
};
