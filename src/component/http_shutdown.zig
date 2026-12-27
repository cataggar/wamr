//! Graceful shutdown of `zamr serve` on SIGINT and SIGTERM (#918).

const std = @import("std");
const builtin = @import("builtin");
const Waker = @import("waker.zig").Waker;

/// `zamr serve` graceful-shutdown state (#918). Set by the async-signal-safe
/// SIGINT/SIGTERM handler and observed by the accept loop in
/// `serveLoadedHttpComponent`. `requested` is the source of
/// truth; `wake_fd` is the write end of a self-pipe the
/// handler pokes to wake a `poll()` parked on the listener. Process-global
/// because a process serves at most one long-lived listener at a time; the
/// finite-`max_requests` unit-test path never installs the handler, so it
/// leaves these untouched.
pub var requested: std.atomic.Value(bool) = .init(false);
var wake_fd: std.atomic.Value(i32) = .init(-1);

/// The self-pipe waker the accept loop parks on and the signal handler
/// pokes. Owned by the arm/disarm pair below; the loop borrows its
/// `read_fd`. Process-global for the same single-listener reason as the
/// flag above. Only touched on the main (control-flow) path — never
/// inside the signal handler, which reads `wake_fd` instead.
pub var waker: ?Waker = null;
var armed: bool = false;

/// Block SIGINT/SIGTERM on the calling (main) thread. Call this as early
/// as possible — *before* the multi-second component decode + JIT compile
/// — so a signal that races startup is held **pending** instead of being
/// lost. A blocked signal becomes pending even when its disposition is
/// `SIG_IGN` (the accept loop's process inherits `SIG_IGN` for SIGINT from
/// a background shell, and Zig's startup momentarily resets the
/// disposition via a `system(3)`-style helper); `arm` later
/// installs the real handler and unblocks, at which point the pending
/// signal is delivered to it. This is what makes the task's
/// `sleep 1; kill -INT` startup-race reproduction exit cleanly (#918).
/// A no-op on Windows (the `switch` keeps the POSIX arm out of the
/// Windows build).
pub fn blockSignals() void {
    switch (builtin.os.tag) {
        .windows => return,
        else => setSignalMask(std.posix.SIG.BLOCK),
    }
}

/// Unblock SIGINT/SIGTERM on the calling thread, delivering any instance
/// that went pending while blocked. Called by `arm` *after*
/// the handler is installed so a startup-race signal fires into the
/// handler rather than the (possibly `SIG_IGN`) startup disposition.
fn unblockSignals() void {
    switch (builtin.os.tag) {
        .windows => return,
        else => setSignalMask(std.posix.SIG.UNBLOCK),
    }
}

fn setSignalMask(how: u32) void {
    switch (builtin.os.tag) {
        .windows => return,
        else => {
            var set = std.posix.sigemptyset();
            std.posix.sigaddset(&set, std.posix.SIG.INT);
            std.posix.sigaddset(&set, std.posix.SIG.TERM);
            std.posix.sigprocmask(how, &set, null);
        },
    }
}

/// Arm the portable `zamr serve` SIGINT/SIGTERM graceful-shutdown path.
/// Creates the self-pipe waker, publishes its write end for the handler,
/// installs the async-signal-safe handler, and finally unblocks the
/// signals (see `blockSignals`). Call this *late* — right
/// before entering the accept loop, once all of startup's signal
/// manipulation is done — so the handler installed here survives to
/// service the shutdown. Idempotent and a no-op on Windows; pair with
/// `disarm` on teardown.
pub fn arm() void {
    if (comptime builtin.os.tag == .windows) return;
    if (armed) return;
    armed = true;
    requested.store(false, .release);
    waker = Waker.init() catch null;
    if (waker) |w| wake_fd.store(w.write_fd, .release);
    installHandler();
    // Deliver any SIGINT/SIGTERM that went pending during startup now that
    // the real handler is in place.
    unblockSignals();
}

/// Tear down the shutdown waker installed by `arm`. Stops
/// publishing the write fd before closing it so a late signal can't write
/// into a closed / reused descriptor. Idempotent; no-op on Windows.
pub fn disarm() void {
    if (comptime builtin.os.tag == .windows) return;
    wake_fd.store(-1, .release);
    if (waker) |*w| w.deinit();
    waker = null;
    armed = false;
}

/// SIGINT/SIGTERM handler: request an orderly shutdown of the
/// `wasi:http/service` accept loop. Async-signal-safe — it only stores
/// an atomic flag and writes one byte to the shutdown self-pipe so a
/// `poll()` parked on the accept path wakes immediately. All teardown
/// (listener close, component `deinit`, allocator cleanup) then runs on
/// the normal control-flow path once the loop unwinds; nothing unsafe
/// (allocation, `deinit`, buffered I/O) happens inside the handler.
/// (#918)
fn request() void {
    requested.store(true, .release);
    const fd = wake_fd.load(.acquire);
    if (fd >= 0) {
        const byte = [_]u8{1};
        // Best-effort, async-signal-safe wake. Errors (EINTR / EAGAIN /
        // EPIPE) are ignored — the atomic flag is the source of truth;
        // the byte only unblocks a `poll()` on the read end.
        _ = std.posix.system.write(fd, &byte, 1);
    }
}

/// Per-platform `callconv(.c)` trampolines into `request`.
/// The signal-handler function-pointer type is `fn (SIG)` where `SIG`
/// is the platform's signal enum, which differs between the raw Linux
/// (`std.os.linux.SIG`) and the libc/BSD (`std.posix.SIG`) ABIs — hence
/// two thin wrappers. Only the one referenced by the active target is
/// analyzed (lazy analysis), so neither is compiled on Windows. (#918)
fn signalHandlerLinux(_: std.os.linux.SIG) callconv(.c) void {
    request();
}

fn signalHandlerPosix(_: std.posix.SIG) callconv(.c) void {
    request();
}

fn installHandler() void {
    switch (builtin.os.tag) {
        .windows => return,
        .linux => {
            // Use the raw linux sigaction syscall: when libc is linked
            // (musl) the std.posix wrapper expects `c.common_linux_Sigaction`
            // which has a different layout than `std.os.linux.Sigaction`
            // and rejects this struct. The raw syscall takes
            // `linux.Sigaction` directly on every linux target.
            const linux = std.os.linux;
            var act: linux.Sigaction = .{
                .handler = .{ .handler = signalHandlerLinux },
                .mask = linux.sigemptyset(),
                // SA_RESETHAND: a *second* SIGINT (impatient Ctrl-C)
                // falls through to the default disposition and terminates
                // the process, so shutdown can never wedge.
                .flags = linux.SA.RESETHAND,
            };
            _ = linux.sigaction(linux.SIG.INT, &act, null);
            _ = linux.sigaction(linux.SIG.TERM, &act, null);
        },
        else => {
            // macOS / BSD: the libc `sigaction` wrapper matches
            // `std.posix.Sigaction`'s layout, so use it directly. This is
            // what fixes the macOS `Popen(-2)` shutdown failure (#918):
            // previously no handler was installed off-Linux.
            var act: std.posix.Sigaction = .{
                .handler = .{ .handler = signalHandlerPosix },
                .mask = std.posix.sigemptyset(),
                .flags = std.posix.SA.RESETHAND,
            };
            std.posix.sigaction(std.posix.SIG.INT, &act, null);
            std.posix.sigaction(std.posix.SIG.TERM, &act, null);
        },
    }
}
