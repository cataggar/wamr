//! CLI sandboxing limit flags (`--fuel`, `--timeout`, `--max-memory`,
//! `--max-table-elements`) and legacy limit flag handling (`--heap-size`,
//! `--stack-size`), shared between `wamr run` and `wamr serve`.

const std = @import("std");
const wamr = @import("wamr");

pub const Watchdog = wamr.timeout_watchdog.Watchdog;

pub const SandboxFlags = struct {
    /// Deterministic fuel limit (`--fuel <N>`, N > 0).
    fuel: ?u64 = null,
    /// Wall-clock cooperative timeout in milliseconds (`--timeout <ms>`, ms > 0).
    timeout_ms: ?u64 = null,
    /// Maximum linear memory size in bytes (`--max-memory <bytes>`).
    max_memory_bytes: ?u64 = null,
    /// Maximum table element count (`--max-table-elements <N>`).
    max_table_elements: ?u32 = null,

    /// Convert `max_memory_bytes` to whole 64 KiB Wasm pages using overflow-safe u64 math.
    pub fn maxMemoryPages(self: SandboxFlags) ?u32 {
        const bytes = self.max_memory_bytes orelse return null;
        const pages_u64 = bytes / wamr.types.MemoryInstance.page_size;
        return @intCast(@min(pages_u64, @as(u64, std.math.maxInt(u32))));
    }

    /// Return the AOT/JIT u32 fuel budget, rejecting values above u32 max instead of truncating.
    pub fn aotFuelBudget(self: SandboxFlags) error{FuelExceedsAotLimit}!?u32 {
        const f = self.fuel orelse return null;
        if (f > std.math.maxInt(u32)) return error.FuelExceedsAotLimit;
        return @intCast(f);
    }

    /// Return the interpreter fuel budget. When `--timeout` is active without `--fuel`,
    /// use maxInt(u64) so `default_fuel` does not preempt the wall-clock deadline.
    pub fn interpFuelBudget(self: SandboxFlags) u64 {
        if (self.fuel) |f| return f;
        if (self.timeout_ms != null) return std.math.maxInt(u64);
        return wamr.interp.default_fuel;
    }

    pub fn anyLimitActive(self: SandboxFlags) bool {
        return self.fuel != null or
            self.timeout_ms != null or
            self.max_memory_bytes != null or
            self.max_table_elements != null;
    }
};

pub const ParseOutcome = union(enum) {
    not_matched,
    matched,
    err: u8,
};

fn takeFlagValue(flag: []const u8, args: []const []const u8, index: *usize) ?[]const u8 {
    const arg = args[index.*];
    if (std.mem.eql(u8, arg, flag)) {
        if (index.* + 1 >= args.len) return null;
        index.* += 1;
        return args[index.*];
    }
    if (arg.len > flag.len and std.mem.startsWith(u8, arg, flag) and arg[flag.len] == '=') {
        return arg[flag.len + 1 ..];
    }
    return null;
}

fn matchesFlag(arg: []const u8, flag: []const u8) bool {
    return std.mem.eql(u8, arg, flag) or
        (arg.len > flag.len and std.mem.startsWith(u8, arg, flag) and arg[flag.len] == '=');
}

/// Parse one CLI sandbox option (`--fuel`, `--timeout`, `--max-memory`,
/// `--max-table-elements`) or reject legacy `--heap-size`.
/// Supports both `--flag=VAL` and `--flag VAL`.
pub fn tryParseArg(flags: *SandboxFlags, args: []const []const u8, index: *usize) ParseOutcome {
    const arg = args[index.*];

    if (matchesFlag(arg, "--fuel")) {
        if (flags.fuel != null) {
            std.debug.print("error: --fuel specified more than once\n", .{});
            return .{ .err = 2 };
        }
        const val = takeFlagValue("--fuel", args, index) orelse {
            std.debug.print("error: --fuel requires a positive integer value\n", .{});
            return .{ .err = 2 };
        };
        const parsed = std.fmt.parseInt(u64, val, 10) catch {
            std.debug.print("error: invalid --fuel value '{s}'\n", .{val});
            return .{ .err = 2 };
        };
        if (parsed == 0) {
            std.debug.print("error: --fuel must be greater than zero\n", .{});
            return .{ .err = 2 };
        }
        flags.fuel = parsed;
        return .matched;
    }

    if (matchesFlag(arg, "--timeout")) {
        if (flags.timeout_ms != null) {
            std.debug.print("error: --timeout specified more than once\n", .{});
            return .{ .err = 2 };
        }
        const val = takeFlagValue("--timeout", args, index) orelse {
            std.debug.print("error: --timeout requires a positive integer millisecond value\n", .{});
            return .{ .err = 2 };
        };
        const parsed = std.fmt.parseInt(u64, val, 10) catch {
            std.debug.print("error: invalid --timeout value '{s}'\n", .{val});
            return .{ .err = 2 };
        };
        if (parsed == 0) {
            std.debug.print("error: --timeout must be greater than zero\n", .{});
            return .{ .err = 2 };
        }
        flags.timeout_ms = parsed;
        return .matched;
    }

    if (matchesFlag(arg, "--max-memory")) {
        if (flags.max_memory_bytes != null) {
            std.debug.print("error: --max-memory specified more than once\n", .{});
            return .{ .err = 2 };
        }
        const val = takeFlagValue("--max-memory", args, index) orelse {
            std.debug.print("error: --max-memory requires a non-negative byte count\n", .{});
            return .{ .err = 2 };
        };
        const parsed = std.fmt.parseInt(u64, val, 10) catch {
            std.debug.print("error: invalid --max-memory value '{s}'\n", .{val});
            return .{ .err = 2 };
        };
        flags.max_memory_bytes = parsed;
        return .matched;
    }

    if (matchesFlag(arg, "--max-table-elements")) {
        if (flags.max_table_elements != null) {
            std.debug.print("error: --max-table-elements specified more than once\n", .{});
            return .{ .err = 2 };
        }
        const val = takeFlagValue("--max-table-elements", args, index) orelse {
            std.debug.print("error: --max-table-elements requires a non-negative integer count\n", .{});
            return .{ .err = 2 };
        };
        const parsed = std.fmt.parseInt(u32, val, 10) catch {
            std.debug.print("error: invalid --max-table-elements value '{s}'\n", .{val});
            return .{ .err = 2 };
        };
        flags.max_table_elements = parsed;
        return .matched;
    }

    if (matchesFlag(arg, "--heap-size")) {
        std.debug.print("error: --heap-size is not supported; use --max-memory=<bytes> instead\n", .{});
        return .{ .err = 2 };
    }

    return .not_matched;
}

/// Handle `--stack-size`: active in interpreter-only builds, explicitly rejected
/// in AOT/JIT builds so callers never assume an inactive limit is enforced.
pub fn tryParseStackSize(stack_size: *u32, args: []const []const u8, index: *usize) ParseOutcome {
    const arg = args[index.*];
    if (!matchesFlag(arg, "--stack-size")) return .not_matched;
    if (comptime wamr.config.interp and !wamr.config.aot) {
        const val = takeFlagValue("--stack-size", args, index) orelse {
            std.debug.print("error: --stack-size requires a positive integer value\n", .{});
            return .{ .err = 2 };
        };
        const parsed = std.fmt.parseInt(u32, val, 10) catch {
            std.debug.print("error: invalid --stack-size value '{s}'\n", .{val});
            return .{ .err = 2 };
        };
        if (parsed == 0) {
            std.debug.print("error: --stack-size must be greater than zero\n", .{});
            return .{ .err = 2 };
        }
        stack_size.* = parsed;
        return .matched;
    } else {
        std.debug.print("error: --stack-size is only supported in interpreter builds (not AOT/JIT)\n", .{});
        return .{ .err = 2 };
    }
}

/// Target state for an AOT cooperative timeout watchdog. Must stay pinned
/// until `Watchdog.stop()` returns.
pub const AotWatchdogTarget = struct {
    flag: *std.atomic.Value(u32),
    inst: *wamr.aot_runtime.AotInstance,
    manager: ?*wamr.thread_manager.ThreadManager = null,

    fn trigger(ctx: ?*anyopaque) void {
        const self: *AotWatchdogTarget = @ptrCast(@alignCast(ctx.?));
        self.flag.store(1, .release);
        self.inst.requestCancel();
        if (self.manager) |tm| tm.signalTrap();
    }
};

/// Arm a cooperative timeout watchdog against an `AotInstance` (and optional
/// WASI thread group), retrying on expiry so cancellation cannot be lost.
pub fn startAotWatchdog(
    wd: *Watchdog,
    timeout_ms: ?u64,
    target: *AotWatchdogTarget,
) !void {
    try wd.start(timeout_ms, AotWatchdogTarget.trigger, @ptrCast(target), true);
}

/// Target state for an interpreter cooperative timeout watchdog (wakes
/// shared-memory `atomic.wait` waiters and any active WASI thread group).
pub const InterpWatchdogTarget = struct {
    flag: *std.atomic.Value(u32),
    inst: *wamr.types.ModuleInstance,
    manager: ?*wamr.thread_manager.ThreadManager = null,

    fn trigger(ctx: ?*anyopaque) void {
        const self: *InterpWatchdogTarget = @ptrCast(@alignCast(ctx.?));
        self.flag.store(1, .release);
        for (self.inst.memories) |mem| _ = mem.cancelWaiters() catch {};
        if (self.manager) |tm| tm.signalTrap();
    }
};

/// Arm a cooperative timeout watchdog for interpreter execution.
pub fn startInterpWatchdog(
    wd: *Watchdog,
    timeout_ms: ?u64,
    target: *InterpWatchdogTarget,
) !void {
    try wd.start(timeout_ms, InterpWatchdogTarget.trigger, @ptrCast(target), true);
}

/// Print a consistent AOT trap diagnostic, distinguishing fuel exhaustion and timeout.
pub fn printAotTrapError(
    inst: *wamr.aot_runtime.AotInstance,
    err: wamr.aot_runtime.ScalarCallError,
    timed_out: bool,
) void {
    if (timed_out) {
        std.debug.print("error: execution timed out\n", .{});
        return;
    }
    if (err == error.WasmTrap) {
        switch (wamr.aot_runtime.lastTrapReason(inst)) {
            .timed_out => {
                std.debug.print("error: execution timed out\n", .{});
                return;
            },
            .fuel_exhausted => {
                std.debug.print("error: fuel exhausted\n", .{});
                return;
            },
            .unreachable_or_invalid_table_use,
            .integer_divide_by_zero,
            .integer_overflow,
            .invalid_conversion_to_integer,
            .stack_overflow,
            .host_import_failed,
            .unresolved_import,
            => |reason| {
                std.debug.print("Error: AOT execution failed: {s}\n", .{wamr.aot_runtime.trapReasonText(reason)});
                return;
            },
            .unaligned_atomic => {
                std.debug.print("Error: AOT execution failed: UnalignedAtomicAccess\n", .{});
                return;
            },
            .expected_shared_memory => {
                std.debug.print("Error: AOT execution failed: ExpectedSharedMemory\n", .{});
                return;
            },
            .out_of_bounds_memory => {
                std.debug.print("Error: AOT execution failed: OutOfBoundsMemoryAccess\n", .{});
                return;
            },
            .uncaught_exception => {
                std.debug.print("Error: AOT execution failed: UncaughtException\n", .{});
                return;
            },
            .unknown, .guest_exit => {},
        }
    }
    std.debug.print("Error: AOT execution failed: {}\n", .{err});
}

/// Print a consistent interpreter trap diagnostic, distinguishing fuel exhaustion and timeout.
pub fn printInterpTrapError(err: anyerror, timed_out: bool) void {
    if (timed_out) {
        std.debug.print("error: execution timed out\n", .{});
        return;
    }
    if (err == error.OutOfFuel) {
        std.debug.print("error: fuel exhausted\n", .{});
        return;
    }
    std.debug.print("Error: execution trapped: {s}\n", .{@errorName(err)});
}

/// Shared CLI usage lines for sandboxing flags.
pub const usage_options =
    \\  --fuel <N>               Deterministic execution fuel limit (N > 0).
    \\                           Requires interpreter, JIT (`-Djit=true`), or a
    \\                           fuel-metered `.cwasm`.
    \\  --timeout <ms>           Cooperative wall-clock execution deadline in
    \\                           milliseconds (ms > 0).
    \\  --max-memory <bytes>     Cap linear memory size (initial and memory.grow)
    \\                           in bytes (floored to 64 KiB Wasm pages).
    \\  --max-table-elements <N> Cap table element count (initial and table.grow).
    \\
;

// ── Unit tests ──────────────────────────────────────────────────────────────

const testing = std.testing;

test "sandbox: parses --flag=VAL and --flag VAL forms" {
    var flags: SandboxFlags = .{};
    const args = [_][]const u8{
        "--fuel=12345",
        "--timeout",
        "250",
        "--max-memory=131072",
        "--max-table-elements",
        "64",
    };
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        try testing.expectEqual(ParseOutcome.matched, tryParseArg(&flags, &args, &i));
    }
    try testing.expectEqual(@as(?u64, 12345), flags.fuel);
    try testing.expectEqual(@as(?u64, 250), flags.timeout_ms);
    try testing.expectEqual(@as(?u64, 131072), flags.max_memory_bytes);
    try testing.expectEqual(@as(?u32, 64), flags.max_table_elements);
    try testing.expectEqual(@as(?u32, 2), flags.maxMemoryPages());
    try testing.expectEqual(@as(?u32, 12345), try flags.aotFuelBudget());
}

test "sandbox: allows zero for --max-memory and --max-table-elements" {
    var flags: SandboxFlags = .{};
    const args = [_][]const u8{ "--max-memory", "0", "--max-table-elements=0" };
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        try testing.expectEqual(ParseOutcome.matched, tryParseArg(&flags, &args, &i));
    }
    try testing.expectEqual(@as(?u32, 0), flags.maxMemoryPages());
    try testing.expectEqual(@as(?u32, 0), flags.max_table_elements);
}

test "sandbox: maxMemoryPages handles sub-page and u64 max without overflow" {
    try testing.expectEqual(@as(?u32, 0), (SandboxFlags{ .max_memory_bytes = 65535 }).maxMemoryPages());
    try testing.expectEqual(@as(?u32, 1), (SandboxFlags{ .max_memory_bytes = 65536 }).maxMemoryPages());
    try testing.expectEqual(@as(?u32, 1), (SandboxFlags{ .max_memory_bytes = 131071 }).maxMemoryPages());
    try testing.expectEqual(@as(?u32, std.math.maxInt(u32)), (SandboxFlags{ .max_memory_bytes = std.math.maxInt(u64) }).maxMemoryPages());
    try testing.expectEqual(@as(?u32, null), (SandboxFlags{}).maxMemoryPages());
}

test "sandbox: rejects zero/invalid/duplicate/missing values and --heap-size" {
    const bad_cases = [_][]const []const u8{
        &.{"--fuel=0"},
        &.{ "--fuel", "0" },
        &.{"--fuel"},
        &.{"--fuel=-1"},
        &.{"--fuel=abc"},
        &.{"--fuel=99999999999999999999999999"},
        &.{"--timeout=0"},
        &.{"--timeout"},
        &.{"--timeout=-5"},
        &.{"--max-memory"},
        &.{"--max-memory=-1"},
        &.{"--max-memory=notanumber"},
        &.{"--max-table-elements"},
        &.{"--max-table-elements=4294967296"},
        &.{"--max-table-elements=-1"},
        &.{"--heap-size=65536"},
        &.{ "--heap-size", "65536" },
    };
    for (bad_cases) |case| {
        var flags: SandboxFlags = .{};
        var i: usize = 0;
        const outcome = tryParseArg(&flags, case, &i);
        try testing.expectEqual(ParseOutcome{ .err = 2 }, outcome);
    }

    // Duplicates rejected
    {
        var flags: SandboxFlags = .{};
        const dup = [_][]const u8{ "--fuel=10", "--fuel=20" };
        var i: usize = 0;
        try testing.expectEqual(ParseOutcome.matched, tryParseArg(&flags, &dup, &i));
        i += 1;
        try testing.expectEqual(ParseOutcome{ .err = 2 }, tryParseArg(&flags, &dup, &i));
    }
}

test "sandbox: aotFuelBudget rejects > u32 max instead of truncating" {
    const big = SandboxFlags{ .fuel = @as(u64, std.math.maxInt(u32)) + 1 };
    try testing.expectError(error.FuelExceedsAotLimit, big.aotFuelBudget());
    const exact = SandboxFlags{ .fuel = std.math.maxInt(u32) };
    try testing.expectEqual(@as(?u32, std.math.maxInt(u32)), try exact.aotFuelBudget());
}

test "sandbox: interpFuelBudget uses maxInt(u64) when only --timeout is set" {
    const timeout_only = SandboxFlags{ .timeout_ms = 50 };
    try testing.expectEqual(std.math.maxInt(u64), timeout_only.interpFuelBudget());
    const explicit = SandboxFlags{ .fuel = 500, .timeout_ms = 50 };
    try testing.expectEqual(@as(u64, 500), explicit.interpFuelBudget());
}
