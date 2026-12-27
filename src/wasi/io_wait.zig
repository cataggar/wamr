const std = @import("std");
const builtin = @import("builtin");
const config = @import("config");
const execution_context = @import("../runtime/common/execution_context.zig");
const thread_manager = @import("thread_manager.zig");
const wasi = @import("wasi.zig");
const windows_poll = @import("../platform/windows_poll.zig");

pub const blocking_slice_ms: i32 = 20;
pub const BlockingWait = enum { ready, timed_out, terminated, failed };
pub const PosixPollFd = if (builtin.os.tag == .windows) struct {} else std.posix.pollfd;

fn activeExecutionTerminating(ctx: *wasi.WasiCtx) bool {
    if (ctx.isTerminating() or ctx.isSandboxCancelled()) return true;
    if (execution_context.current()) |thread_ctx| {
        if (thread_ctx.threadGroup(thread_manager.ThreadManager)) |manager| {
            return manager.isTerminatingForContext(thread_ctx);
        }
    }
    return false;
}

fn activeExecutionTerminatingOpaque(raw: *const anyopaque) bool {
    const ctx: *wasi.WasiCtx = @ptrCast(@alignCast(@constCast(raw)));
    return activeExecutionTerminating(ctx);
}

pub fn activeWindowsCancelHandle(ctx: *wasi.WasiCtx) ?*anyopaque {
    if (execution_context.current()) |thread_ctx| {
        if (thread_ctx.threadGroup(thread_manager.ThreadManager)) |manager| {
            if (manager.windowsCancelHandleForContext(thread_ctx)) |handle|
                return handle;
        }
    }
    return ctx.termination.windowsCancelHandle();
}

pub fn waitForReadiness(
    ctx: *wasi.WasiCtx,
    fds: []PosixPollFd,
    timeout_ms: i32,
) BlockingWait {
    if (comptime builtin.os.tag == .windows) unreachable;
    const has_sandbox_cancel = ctx.sandbox_cancel_flag != null;
    if (comptime !config.lib_wasi_threads) {
        if (!has_sandbox_cancel) {
            const ready = std.posix.poll(fds, timeout_ms) catch return .failed;
            return if (ready > 0) .ready else .timed_out;
        }
    }
    const slice_cap: i32 = if (has_sandbox_cancel) 10 else blocking_slice_ms;
    var remaining_ms: i64 = timeout_ms;
    while (true) {
        if (activeExecutionTerminating(ctx)) return .terminated;
        const slice: i32 = if (remaining_ms < 0)
            slice_cap
        else
            @intCast(@min(remaining_ms, @as(i64, slice_cap)));
        const ready = std.posix.poll(fds, slice) catch return .failed;
        if (ready > 0) return .ready;
        if (remaining_ms >= 0) {
            remaining_ms -= slice;
            if (remaining_ms <= 0) return .timed_out;
        }
    }
}

pub fn waitForWindowsReadiness(
    ctx: *wasi.WasiCtx,
    inputs: []windows_poll.ReadInput,
    timeout_ms: i32,
) BlockingWait {
    if (comptime builtin.os.tag != .windows) unreachable;
    const cancel_handle = activeWindowsCancelHandle(ctx);
    const has_sandbox_cancel = ctx.sandbox_cancel_flag != null;
    if (comptime !config.lib_wasi_threads) {
        if (!has_sandbox_cancel) {
            return switch (windows_poll.waitForReadiness(
                ctx.allocator,
                cancel_handle,
                inputs,
                timeout_ms,
            )) {
                .ready => .ready,
                .timed_out => .timed_out,
                .cancelled => .terminated,
                .failed => .failed,
            };
        }
    }
    if (activeExecutionTerminating(ctx)) return .terminated;
    if (cancel_handle != null and !has_sandbox_cancel) {
        return switch (windows_poll.waitForReadiness(
            ctx.allocator,
            cancel_handle,
            inputs,
            timeout_ms,
        )) {
            .ready => .ready,
            .timed_out => .timed_out,
            .cancelled => .terminated,
            .failed => .failed,
        };
    }

    return switch (windows_poll.waitForReadinessControlled(
        ctx.allocator,
        cancel_handle,
        inputs,
        timeout_ms,
        .{
            .context = ctx,
            .should_terminate = activeExecutionTerminatingOpaque,
        },
    )) {
        .ready => .ready,
        .timed_out => .timed_out,
        .cancelled => .terminated,
        .failed => .failed,
    };
}

test "Windows pipe readiness keeps one delayed worker across sandbox checks" {
    if (comptime builtin.os.tag != .windows) return error.SkipZigTest;

    const windows = std.os.windows;
    const TestApi = struct {
        extern "kernel32" fn CreatePipe(
            read: *windows.HANDLE,
            write: *windows.HANDLE,
            attributes: ?*windows.SECURITY_ATTRIBUTES,
            size: windows.DWORD,
        ) callconv(.winapi) windows.BOOL;
        extern "kernel32" fn WriteFile(
            file: windows.HANDLE,
            buffer: *const anyopaque,
            length: windows.DWORD,
            written: ?*windows.DWORD,
            overlapped: ?*anyopaque,
        ) callconv(.winapi) windows.BOOL;
    };

    var read = windows.INVALID_HANDLE_VALUE;
    var write = windows.INVALID_HANDLE_VALUE;
    try std.testing.expect(TestApi.CreatePipe(&read, &write, null, 0).toBool());
    defer windows.CloseHandle(read);
    defer windows.CloseHandle(write);

    var written: windows.DWORD = 0;
    const byte = "x";
    try std.testing.expect(
        TestApi.WriteFile(write, byte.ptr, 1, &written, null).toBool(),
    );

    const ctx = try wasi.WasiCtx.init(std.testing.allocator, std.testing.io);
    defer ctx.deinit();
    var cancelled = std.atomic.Value(u32).init(0);
    ctx.setSandboxCancelFlag(&cancelled);

    windows_poll.setPipeWorkerStartDelayForTesting(50);
    defer windows_poll.setPipeWorkerStartDelayForTesting(0);
    var inputs = [_]windows_poll.ReadInput{.{ .handle = read }};
    try std.testing.expectEqual(
        BlockingWait.ready,
        waitForWindowsReadiness(ctx, &inputs, 200),
    );
    try std.testing.expectEqual(windows_poll.InputStatus.ready, inputs[0].status);
}
