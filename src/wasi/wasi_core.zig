//! Pure WASI core logic decoupled from the interpreter's ExecEnv.
//!
//! Each function takes raw arguments and a linear-memory slice, making the
//! logic reusable by both the interpreter path (via host_functions.zig) and
//! AOT/JIT paths that provide memory directly.

const std = @import("std");
const builtin = @import("builtin");
const platform = @import("../platform/platform.zig");
const wasi = @import("wasi.zig");

// ── WASI errno constants ──────────────────────────────────────────────

pub const WASI_ESUCCESS: i32 = 0;
pub const WASI_EBADF: i32 = 8;
pub const WASI_EINVAL: i32 = 28;
pub const WASI_ENOSYS: i32 = 52;

// ── WASI clock IDs ────────────────────────────────────────────────────

pub const WASI_CLOCK_REALTIME: i32 = 0;
pub const WASI_CLOCK_MONOTONIC: i32 = 1;
pub const WASI_CLOCK_PROCESS_CPUTIME: i32 = 2;
pub const WASI_CLOCK_THREAD_CPUTIME: i32 = 3;

// ── Memory helpers ────────────────────────────────────────────────────

/// Whether the `len` bytes at `offset` are all in linear memory.
pub fn inMemory(mem: []const u8, offset: u64, len: u64) bool {
    return offset <= mem.len and len <= mem.len - offset;
}

pub const Iovec = struct { ptr: u32, len: u32 };

/// Element `index` of the list of buffers at `list`, or null if the element or
/// its buffer is not in linear memory. Do not read the element again after this
/// check: the call itself or another thread may have changed it.
pub fn readIovec(mem: []const u8, list: u32, index: u32) ?Iovec {
    const at = list + @as(u64, index) * 8;
    if (!inMemory(mem, at, 8)) return null;
    const element = mem[@intCast(at)..][0..8];
    const ptr = std.mem.readInt(u32, element[0..4], .little);
    const len = std.mem.readInt(u32, element[4..8], .little);
    return if (inMemory(mem, ptr, len)) .{ .ptr = ptr, .len = len } else null;
}

/// Read a little-endian u32 from linear memory at the given offset.
pub fn memReadU32(mem: []const u8, offset: u32) ?u32 {
    if (!inMemory(mem, offset, 4)) return null;
    return std.mem.readInt(u32, mem[offset..][0..4], .little);
}

/// Read a little-endian u64 from linear memory at the given offset.
pub fn memReadU64(mem: []const u8, offset: u32) ?u64 {
    if (!inMemory(mem, offset, 8)) return null;
    return std.mem.readInt(u64, mem[offset..][0..8], .little);
}

/// Read a little-endian u16 from linear memory at the given offset.
pub fn memReadU16(mem: []const u8, offset: u32) ?u16 {
    if (!inMemory(mem, offset, 2)) return null;
    return std.mem.readInt(u16, mem[offset..][0..2], .little);
}

/// Write a little-endian u32 to linear memory at the given offset.
pub fn memWriteU32(mem: []u8, offset: u32, val: u32) bool {
    if (!inMemory(mem, offset, 4)) return false;
    std.mem.writeInt(u32, mem[offset..][0..4], val, .little);
    return true;
}

/// Write a little-endian u16 to linear memory at the given offset.
pub fn memWriteU16(mem: []u8, offset: u32, val: u16) bool {
    if (!inMemory(mem, offset, 2)) return false;
    std.mem.writeInt(u16, mem[offset..][0..2], val, .little);
    return true;
}

/// Write a little-endian u64 to linear memory at the given offset.
pub fn memWriteU64(mem: []u8, offset: u32, val: u64) bool {
    if (!inMemory(mem, offset, 8)) return false;
    std.mem.writeInt(u64, mem[offset..][0..8], val, .little);
    return true;
}

// ── Core WASI functions ───────────────────────────────────────────────

/// Core logic for `fd_write`.  Walks the iov array for stdout/stderr,
/// writes the data via `std.debug.print`, and stores the byte count at
/// `nwritten_ptr`. Under `zig test` the actual print is suppressed so
/// unit-test runs don't pollute the test runner's stdio.
pub fn fdWriteCore(mem: []u8, fd: i32, iovs_ptr: u32, iovs_len: u32, nwritten_ptr: u32) i32 {
    // Only support stdout (1) and stderr (2)
    if (fd != 1 and fd != 2) return WASI_EBADF;

    var total_written: u32 = 0;
    for (0..iovs_len) |i| {
        const iov = readIovec(mem, iovs_ptr, @intCast(i)) orelse break;
        if (iov.len > std.math.maxInt(u32) - total_written) break;
        const data = mem[iov.ptr..][0..iov.len];
        if (!@import("builtin").is_test) {
            std.debug.print("{s}", .{data});
        }
        total_written += iov.len;
    }

    return if (memWriteU32(mem, nwritten_ptr, total_written)) WASI_ESUCCESS else WASI_EINVAL;
}

/// Core logic for `fd_seek` — not supported, returns `ENOSYS`.
pub fn fdSeekCore() i32 {
    return WASI_ENOSYS;
}

/// Core logic for `fd_close`.  Accepts stdin/stdout/stderr (0-2);
/// returns `EBADF` for everything else.
pub fn fdCloseCore(fd: i32) i32 {
    return if (fd >= 0 and fd <= 2) WASI_ESUCCESS else WASI_EBADF;
}

/// Core logic for `fd_fdstat_get`.  Fills the 24-byte fdstat struct in
/// linear memory for the standard file descriptors.
pub fn fdFdstatGetCore(mem: []u8, fd: i32, buf_ptr: u32) i32 {
    if (fd < 0 or fd > 2) return WASI_EBADF;

    // fdstat struct: fs_filetype(u8) + fs_flags(u16) + padding +
    //               fs_rights_base(u64) + fs_rights_inheriting(u64) = 24 bytes
    if (!inMemory(mem, buf_ptr, 24)) return WASI_EINVAL;

    const fdstat = mem[buf_ptr..][0..24];
    @memset(fdstat, 0);
    // fs_filetype: 2 = character device (for stdin/stdout/stderr)
    fdstat[0] = 2;
    // fs_rights_base: allow fd_write
    std.mem.writeInt(u64, fdstat[8..16], 0x1FFFFFFF, .little);

    return WASI_ESUCCESS;
}

/// Core logic for `fd_prestat_get` — no preopened dirs, returns `EBADF`.
pub fn fdPrestatGetCore() i32 {
    return WASI_EBADF;
}

/// Core logic for `fd_prestat_dir_name` — no preopened dirs, returns `EBADF`.
pub fn fdPrestatDirNameCore() i32 {
    return WASI_EBADF;
}

/// Core logic for `clock_time_get`.  Writes the current time in
/// nanoseconds to `time_ptr` for the supported clock IDs.
pub fn clockTimeGetCore(mem: []u8, clock_id: i32, time_ptr: u32) i32 {
    if (clock_id < 0 or clock_id > WASI_CLOCK_THREAD_CPUTIME) return WASI_EINVAL;
    const nanos: u64 = if (comptime builtin.os.tag == .linux) blk: {
        const linux = std.os.linux;
        var ts: linux.timespec = undefined;
        const id: linux.clockid_t = @fromBackingInt(@intCast(@as(u32, @intCast(clock_id))));
        const rc = linux.clock_gettime(id, &ts);
        if (linux.errno(rc) != .SUCCESS or ts.sec < 0 or ts.nsec < 0) return WASI_EINVAL;
        const seconds: u64 = @intCast(ts.sec);
        const nanoseconds: u64 = @intCast(ts.nsec);
        if (seconds > (std.math.maxInt(u64) - nanoseconds) / std.time.ns_per_s) return WASI_EINVAL;
        break :blk seconds * std.time.ns_per_s + nanoseconds;
    } else switch (clock_id) {
        WASI_CLOCK_REALTIME => blk: {
            const now = std.Io.Clock.real.now(std.Io.Threaded.global_single_threaded.io());
            break :blk std.math.cast(u64, now.nanoseconds) orelse return WASI_EINVAL;
        },
        WASI_CLOCK_MONOTONIC => platform.timeGetBootUs() * std.time.ns_per_us,
        else => blk: {
            const clock: std.Io.Clock = if (clock_id == WASI_CLOCK_PROCESS_CPUTIME) .cpu_process else .cpu_thread;
            const now = clock.now(std.Io.Threaded.global_single_threaded.io());
            break :blk std.math.cast(u64, now.nanoseconds) orelse return WASI_EINVAL;
        },
    };
    return if (memWriteU64(mem, time_ptr, nanos)) WASI_ESUCCESS else WASI_EINVAL;
}

/// Core logic for `environ_sizes_get`.  Reports zero environment
/// variables by writing 0 to both pointers.
pub fn environSizesGetCore(mem: []u8, count_ptr: u32, buf_size_ptr: u32) i32 {
    const written = memWriteU32(mem, count_ptr, 0) and memWriteU32(mem, buf_size_ptr, 0);
    return if (written) WASI_ESUCCESS else WASI_EINVAL;
}

/// Core logic for `environ_get` — no environment variables to populate.
pub fn environGetCore() i32 {
    return WASI_ESUCCESS;
}

/// Core logic for `args_sizes_get`.  Reports zero arguments by writing
/// 0 to both pointers.
pub fn argsSizesGetCore(mem: []u8, count_ptr: u32, buf_size_ptr: u32) i32 {
    const written = memWriteU32(mem, count_ptr, 0) and memWriteU32(mem, buf_size_ptr, 0);
    return if (written) WASI_ESUCCESS else WASI_EINVAL;
}

/// Core logic for `args_get` — no arguments to populate.
pub fn argsGetCore() i32 {
    return WASI_ESUCCESS;
}

/// Marker for `proc_exit`.  The actual trap signalling is
/// caller-specific (ExecEnv vs AOT), so this function only represents
/// the intent.  The caller is responsible for triggering the trap.
pub fn procExitCore() void {}

/// Core logic for `sched_yield`.  Best-effort cross-platform yield via
/// `std.Thread.yield` (sched_yield on POSIX, SwitchToThread on Windows).
/// Errors are non-fatal: WASI's spec doesn't promise actual rescheduling,
/// so we always report success.
pub fn schedYieldCore() i32 {
    std.Thread.yield() catch {};
    return WASI_ESUCCESS;
}

/// Core logic for `proc_raise`.  Validates the WASI signal number,
/// translates it to the host POSIX number via `wasi.wasiSignalToPosix`,
/// and raises the signal against the current process.
///
/// Under `zig test` we short-circuit before the actual `raise` so the
/// test runner can validate the validation + mapping paths without being
/// killed by SIGTERM / SIGABRT / etc.
///
/// Returns:
///   - `WASI_EINVAL` for `Signal.none` (`0`) or values outside `0..30`.
///   - `WASI_ENOSYS` on platforms without a usable host signal API.
///   - `WASI_ESUCCESS` if the signal was successfully delivered.
pub fn procRaiseCore(sig: i32) i32 {
    if (sig < 0 or sig > 30) return WASI_EINVAL;
    const posix_sig = wasi.wasiSignalToPosix(@intCast(sig)) orelse return WASI_EINVAL;

    if (builtin.is_test) return WASI_ESUCCESS;

    if (comptime builtin.os.tag == .linux) {
        const linux = std.os.linux;
        const sig_enum: linux.SIG = @fromBackingInt(@intCast(@as(u32, posix_sig)));
        const rc = linux.kill(linux.getpid(), sig_enum);
        return switch (linux.errno(rc)) {
            .SUCCESS => WASI_ESUCCESS,
            .INVAL => WASI_EINVAL,
            else => WASI_EINVAL,
        };
    }

    return WASI_ENOSYS;
}

/// Core logic for `clock_res_get`.  Writes the host-reported resolution
/// (in nanoseconds) of the given WASI clock to `resolution_ptr`. Accepts
/// all four WASI clock IDs (realtime, monotonic, process_cputime,
/// thread_cputime) because Linux's `clock_getres` exposes a resolution
/// for each.
pub fn clockResGetCore(mem: []u8, clock_id: i32, resolution_ptr: u32) i32 {
    if (clock_id < 0 or clock_id > WASI_CLOCK_THREAD_CPUTIME) return WASI_EINVAL;
    if (!inMemory(mem, resolution_ptr, 8)) return WASI_EINVAL;

    if (comptime builtin.os.tag == .linux) {
        const linux = std.os.linux;
        var ts: linux.timespec = undefined;
        const id: linux.clockid_t = @fromBackingInt(@intCast(@as(u32, @intCast(clock_id))));
        const rc = linux.clock_getres(id, &ts);
        if (linux.errno(rc) != .SUCCESS) return WASI_EINVAL;
        const ns: u64 =
            @as(u64, @intCast(ts.sec)) * std.time.ns_per_s +
            @as(u64, @intCast(ts.nsec));
        if (!memWriteU64(mem, resolution_ptr, ns)) return WASI_EINVAL;
        return WASI_ESUCCESS;
    }

    // Non-Linux fallback: report 1µs as a conservative resolution. wasi-libc
    // doesn't currently link this on non-Linux hosts, so this only matters
    // for direct embedders.
    if (!memWriteU64(mem, resolution_ptr, std.time.ns_per_us)) return WASI_EINVAL;
    return WASI_ESUCCESS;
}

// ── Tests ─────────────────────────────────────────────────────────────

test "memReadU32: reads little-endian value" {
    const data = [_]u8{ 0x78, 0x56, 0x34, 0x12 };
    try std.testing.expectEqual(@as(u32, 0x12345678), memReadU32(&data, 0).?);
}

test "memReadU32: out-of-bounds returns null" {
    const data = [_]u8{ 0x01, 0x02 };
    try std.testing.expect(memReadU32(&data, 0) == null);
}

test "memWriteU32: writes little-endian value" {
    var buf: [4]u8 = undefined;
    try std.testing.expect(memWriteU32(&buf, 0, 0xDEADBEEF));
    try std.testing.expectEqual(@as(u32, 0xDEADBEEF), memReadU32(&buf, 0).?);
}

test "memWriteU32: out-of-bounds returns false" {
    var buf: [2]u8 = undefined;
    try std.testing.expect(!memWriteU32(&buf, 0, 0));
}

test "memWriteU64: writes little-endian value" {
    var buf: [8]u8 = undefined;
    try std.testing.expect(memWriteU64(&buf, 0, 0x0102030405060708));
    const lo = memReadU32(&buf, 0).?;
    const hi = memReadU32(&buf, 4).?;
    try std.testing.expectEqual(@as(u32, 0x05060708), lo);
    try std.testing.expectEqual(@as(u32, 0x01020304), hi);
}

test "memWriteU64: out-of-bounds returns false" {
    var buf: [4]u8 = undefined;
    try std.testing.expect(!memWriteU64(&buf, 0, 0));
}

test "addresses just below 4 GiB are out of bounds" {
    var mem: [64]u8 = @splat(0);
    for (0..32) |i| {
        const ptr: u32 = std.math.maxInt(u32) - @as(u32, @intCast(i));
        try std.testing.expect(memReadU16(&mem, ptr) == null);
        try std.testing.expect(memReadU32(&mem, ptr) == null);
        try std.testing.expect(memReadU64(&mem, ptr) == null);
        try std.testing.expect(!memWriteU16(&mem, ptr, 1));
        try std.testing.expect(!memWriteU32(&mem, ptr, 1));
        try std.testing.expect(!memWriteU64(&mem, ptr, 1));
        try std.testing.expect(readIovec(&mem, ptr, 0) == null);
        try std.testing.expect(readIovec(&mem, ptr, 5) == null);
        try std.testing.expectEqual(WASI_EINVAL, fdFdstatGetCore(&mem, 1, ptr));
        try std.testing.expectEqual(WASI_EINVAL, clockResGetCore(&mem, WASI_CLOCK_MONOTONIC, ptr));
        try std.testing.expectEqual(WASI_EINVAL, clockTimeGetCore(&mem, WASI_CLOCK_MONOTONIC, ptr));
        try std.testing.expectEqual(WASI_EINVAL, argsSizesGetCore(&mem, 0, ptr));
        try std.testing.expectEqual(WASI_EINVAL, environSizesGetCore(&mem, ptr, 0));
    }
    // The end of this buffer wraps around to its start.
    _ = memWriteU32(&mem, 0, 32);
    _ = memWriteU32(&mem, 4, std.math.maxInt(u32) - 15);
    try std.testing.expect(readIovec(&mem, 0, 0) == null);
    _ = memWriteU32(&mem, 4, 32);
    try std.testing.expectEqual(Iovec{ .ptr = 32, .len = 32 }, readIovec(&mem, 0, 0).?);
    _ = memWriteU32(&mem, 4, 33);
    try std.testing.expect(readIovec(&mem, 0, 0) == null);
}

test "the last bytes of a memory of 4 GiB can be used" {
    if (builtin.os.tag != .linux or @sizeOf(usize) != 8) return error.SkipZigTest;
    const size = 1 << 32;
    const mem = try std.posix.mmap(null, size, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .NORESERVE = true }, -1, 0);
    defer std.posix.munmap(mem);
    try std.testing.expectEqual(WASI_ESUCCESS, fdFdstatGetCore(mem, 1, size - 24));
    try std.testing.expect(memWriteU32(mem, size - 8, size - 16));
    try std.testing.expect(memWriteU32(mem, size - 4, 16));
    try std.testing.expectEqual(Iovec{ .ptr = size - 16, .len = 16 }, readIovec(mem, size - 8, 0).?);
    try std.testing.expect(memWriteU32(mem, size - 4, 17));
    try std.testing.expect(readIovec(mem, size - 8, 0) == null);
    try std.testing.expect(memReadU32(mem, size - 3) == null);
}

test "fdWriteCore: invalid fd returns EBADF" {
    var mem: [64]u8 = undefined;
    try std.testing.expectEqual(WASI_EBADF, fdWriteCore(&mem, 0, 0, 0, 0));
    try std.testing.expectEqual(WASI_EBADF, fdWriteCore(&mem, 3, 0, 0, 0));
}

test "fdWriteCore: stdout with zero iovs succeeds" {
    var mem = @as([64]u8, @splat(0));
    const result = fdWriteCore(&mem, 1, 0, 0, 60);
    try std.testing.expectEqual(WASI_ESUCCESS, result);
    try std.testing.expectEqual(@as(u32, 0), memReadU32(&mem, 60).?);
}

test "fdWriteCore: stdout writes correct byte count" {
    var mem = @as([64]u8, @splat(0));
    // Set up one iov: buf_ptr=16, buf_len=5
    std.mem.writeInt(u32, mem[0..4], 16, .little); // iov[0].buf_ptr
    std.mem.writeInt(u32, mem[4..8], 5, .little); // iov[0].buf_len
    @memcpy(mem[16..21], "hello");

    const result = fdWriteCore(&mem, 1, 0, 1, 60);
    try std.testing.expectEqual(WASI_ESUCCESS, result);
    try std.testing.expectEqual(@as(u32, 5), memReadU32(&mem, 60).?);
}

test "fdSeekCore: returns ENOSYS" {
    try std.testing.expectEqual(WASI_ENOSYS, fdSeekCore());
}

test "fdCloseCore: stdin/stdout/stderr succeed" {
    try std.testing.expectEqual(WASI_ESUCCESS, fdCloseCore(0));
    try std.testing.expectEqual(WASI_ESUCCESS, fdCloseCore(1));
    try std.testing.expectEqual(WASI_ESUCCESS, fdCloseCore(2));
}

test "fdCloseCore: other fds return EBADF" {
    try std.testing.expectEqual(WASI_EBADF, fdCloseCore(3));
    try std.testing.expectEqual(WASI_EBADF, fdCloseCore(-1));
}

test "fdFdstatGetCore: invalid fd returns EBADF" {
    var mem = @as([64]u8, @splat(0));
    try std.testing.expectEqual(WASI_EBADF, fdFdstatGetCore(&mem, 3, 0));
    try std.testing.expectEqual(WASI_EBADF, fdFdstatGetCore(&mem, -1, 0));
}

test "fdFdstatGetCore: out-of-bounds returns EINVAL" {
    var mem = @as([16]u8, @splat(0));
    try std.testing.expectEqual(WASI_EINVAL, fdFdstatGetCore(&mem, 1, 0));
}

test "fdFdstatGetCore: stdout fills struct correctly" {
    var mem = @as([64]u8, @splat(0));
    const result = fdFdstatGetCore(&mem, 1, 0);
    try std.testing.expectEqual(WASI_ESUCCESS, result);
    // fs_filetype = 2 (character device)
    try std.testing.expectEqual(@as(u8, 2), mem[0]);
    // fs_rights_base at offset 8
    const rights = std.mem.readInt(u64, mem[8..16], .little);
    try std.testing.expectEqual(@as(u64, 0x1FFFFFFF), rights);
}

test "fdPrestatGetCore: returns EBADF" {
    try std.testing.expectEqual(WASI_EBADF, fdPrestatGetCore());
}

test "fdPrestatDirNameCore: returns EBADF" {
    try std.testing.expectEqual(WASI_EBADF, fdPrestatDirNameCore());
}

test "clockTimeGetCore: realtime succeeds" {
    var mem = @as([16]u8, @splat(0));
    const result = clockTimeGetCore(&mem, WASI_CLOCK_REALTIME, 0);
    try std.testing.expectEqual(WASI_ESUCCESS, result);
    const nanos = std.mem.readInt(u64, mem[0..8], .little);
    const year_2025 = 1_735_689_600 * std.time.ns_per_s;
    try std.testing.expect(nanos > year_2025);
}

test "clockTimeGetCore: monotonic succeeds" {
    var mem = @as([16]u8, @splat(0));
    const result = clockTimeGetCore(&mem, WASI_CLOCK_MONOTONIC, 0);
    try std.testing.expectEqual(WASI_ESUCCESS, result);
}

test "clockTimeGetCore: CPU clocks succeed" {
    var mem = @as([16]u8, @splat(0));
    for ([_]i32{
        WASI_CLOCK_PROCESS_CPUTIME,
        WASI_CLOCK_THREAD_CPUTIME,
    }) |clock_id| {
        try std.testing.expectEqual(WASI_ESUCCESS, clockTimeGetCore(&mem, clock_id, 0));
        // Windows counts the time of a thread in ticks of about 16 ms.
        if (builtin.os.tag == .linux or clock_id == WASI_CLOCK_PROCESS_CPUTIME)
            try std.testing.expect(memReadU64(&mem, 0).? > 0);
    }
}

test "clockTimeGetCore: invalid clock returns EINVAL" {
    var mem = @as([16]u8, @splat(0));
    try std.testing.expectEqual(WASI_EINVAL, clockTimeGetCore(&mem, 99, 0));
}

test "environSizesGetCore: writes zeroes" {
    var mem = @as([16]u8, @splat(0xFF));
    const result = environSizesGetCore(&mem, 0, 4);
    try std.testing.expectEqual(WASI_ESUCCESS, result);
    try std.testing.expectEqual(@as(u32, 0), memReadU32(&mem, 0).?);
    try std.testing.expectEqual(@as(u32, 0), memReadU32(&mem, 4).?);
}

test "environGetCore: returns ESUCCESS" {
    try std.testing.expectEqual(WASI_ESUCCESS, environGetCore());
}

test "argsSizesGetCore: writes zeroes" {
    var mem = @as([16]u8, @splat(0xFF));
    const result = argsSizesGetCore(&mem, 0, 4);
    try std.testing.expectEqual(WASI_ESUCCESS, result);
    try std.testing.expectEqual(@as(u32, 0), memReadU32(&mem, 0).?);
    try std.testing.expectEqual(@as(u32, 0), memReadU32(&mem, 4).?);
}

test "argsGetCore: returns ESUCCESS" {
    try std.testing.expectEqual(WASI_ESUCCESS, argsGetCore());
}

test "schedYieldCore: returns ESUCCESS" {
    try std.testing.expectEqual(WASI_ESUCCESS, schedYieldCore());
}

test "procRaiseCore: out-of-range signal returns EINVAL" {
    try std.testing.expectEqual(WASI_EINVAL, procRaiseCore(-1));
    try std.testing.expectEqual(WASI_EINVAL, procRaiseCore(31));
    try std.testing.expectEqual(WASI_EINVAL, procRaiseCore(255));
}

test "procRaiseCore: Signal.none returns EINVAL" {
    // WASI 0 = `none`; not a deliverable signal.
    try std.testing.expectEqual(WASI_EINVAL, procRaiseCore(0));
}

test "procRaiseCore: every in-range WASI signal maps under is_test" {
    // The `builtin.is_test` short-circuit prevents an actual `raise`,
    // so this validates that the WASI→POSIX mapping table covers the
    // full witx `signal` range 1..30 without killing the test runner.
    var sig: i32 = 1;
    while (sig <= 30) : (sig += 1) {
        try std.testing.expectEqual(WASI_ESUCCESS, procRaiseCore(sig));
    }
}

test "clockResGetCore: invalid clock_id returns EINVAL" {
    var mem = @as([16]u8, @splat(0));
    try std.testing.expectEqual(WASI_EINVAL, clockResGetCore(&mem, -1, 0));
    try std.testing.expectEqual(WASI_EINVAL, clockResGetCore(&mem, 4, 0));
    try std.testing.expectEqual(WASI_EINVAL, clockResGetCore(&mem, 99, 0));
}

test "clockResGetCore: out-of-bounds resolution_ptr returns EINVAL" {
    var mem = @as([8]u8, @splat(0));
    // resolution_ptr = 4 would write past the end (needs 8 bytes).
    try std.testing.expectEqual(WASI_EINVAL, clockResGetCore(&mem, WASI_CLOCK_MONOTONIC, 4));
}

test "clockResGetCore: monotonic success writes non-zero resolution" {
    var mem = @as([16]u8, @splat(0xFF));
    const result = clockResGetCore(&mem, WASI_CLOCK_MONOTONIC, 0);
    try std.testing.expectEqual(WASI_ESUCCESS, result);
    const ns = std.mem.readInt(u64, mem[0..8], .little);
    try std.testing.expect(ns > 0);
}

test "clockResGetCore: realtime success writes non-zero resolution" {
    var mem = @as([16]u8, @splat(0xFF));
    const result = clockResGetCore(&mem, WASI_CLOCK_REALTIME, 0);
    try std.testing.expectEqual(WASI_ESUCCESS, result);
    const ns = std.mem.readInt(u64, mem[0..8], .little);
    try std.testing.expect(ns > 0);
}
