//! Pure-Zig compute, cold-start, bulk-memory, and SIMD benchmark harness.
//!
//! Compares `wamr` AOT, `wamr` JIT `.fast`, `wamr` JIT `.full`
//! (`WAMR_JIT_FULL_OPT=1`), optional `wasmtime` AOT/JIT, and optional `zwasm`
//! AOT/JIT across pure-Zig `wasm32-wasi` fixtures under
//! `tests/benchmarks/compute/`.
const std = @import("std");
const builtin = @import("builtin");
const benchmark_stats = @import("benchmark_stats.zig");
const fixed = @import("decimal_format.zig").fixed;
const ExactSum = @import("float_sum.zig").ExactSum;
const process_control = @import("process_control.zig");
const Allocator = std.mem.Allocator;

const usage =
    \\Pure-Zig compute, cold-start, bulk-memory, and SIMD benchmark harness.
    \\Run via build.zig:
    \\  zig build bench-compute -- [options]
    \\Or directly after `zig build build-bench-compute`:
    \\  ./zig-out/bin/bench-compute [options]
    \\
    \\Options:
    \\  --samples N           timed samples per measurement (default: 5)
    \\  --warmup N            discarded warmup runs per measurement (default: 1)
    \\  --filter PATTERN      run only fixtures matching PATTERN (repeatable, comma-separated)
    \\  --include-simd        include opt-in SIMD-128 fixture (simd_vec, tracks #1143)
    \\  --skip-compile        omit timed compile-latency section
    \\  --skip-build          reuse existing wamr/wamrc binaries and built .wasm fixtures
    \\  --wasmtime-path PATH  wasmtime executable (default: auto-detect on PATH / ~/.wasmtime/bin)
    \\  --zwasm-path PATH     zwasm executable (default: auto-detect on PATH)
    \\  --wamr-path PATH      wamr runtime executable override
    \\  --wamrc-path PATH     wamrc AOT compiler executable override
    \\  --fixtures-dir DIR    directory containing built *.wasm fixtures
    \\  --out FILE            write Markdown report to FILE
    \\  --json FILE           write structured JSON report to FILE
    \\  --repo-root DIR       repository root (default: search upward from cwd)
    \\  -h, --help            show this help
    \\
;

pub const Category = enum {
    coldstart,
    compute,
    bulk_memory,
    simd,

    pub fn label(self: Category) []const u8 {
        return switch (self) {
            .coldstart => "cold-start",
            .compute => "compute",
            .bulk_memory => "bulk-memory",
            .simd => "simd-128",
        };
    }

    pub fn jsonName(self: Category) []const u8 {
        return switch (self) {
            .coldstart => "coldstart",
            .compute => "compute",
            .bulk_memory => "bulk_memory",
            .simd => "simd",
        };
    }
};

pub const FixtureSpec = struct {
    name: []const u8,
    category: Category,
    wasm_filename: []const u8,
    expected_checksum: ?[]const u8,
    opt_in_simd: bool = false,
    repo_relative_wasm: ?[]const u8 = null,
};

pub const builtin_fixtures = [_]FixtureSpec{
    .{
        .name = "noop",
        .category = .coldstart,
        .wasm_filename = "noop.wasm",
        .expected_checksum = null,
        .repo_relative_wasm = "tests/coldstart/noop.wasm",
    },
    .{
        .name = "small_fib",
        .category = .coldstart,
        .wasm_filename = "small_fib.wasm",
        .expected_checksum = "0x0000000043a53f82",
    },
    .{
        .name = "fib_rec",
        .category = .compute,
        .wasm_filename = "fib_rec.wasm",
        .expected_checksum = "0x0000000000e3d1b0",
    },
    .{
        .name = "sieve",
        .category = .compute,
        .wasm_filename = "sieve.wasm",
        .expected_checksum = "0x475666386c812e72",
    },
    .{
        .name = "matrix",
        .category = .compute,
        .wasm_filename = "matrix.wasm",
        .expected_checksum = "0xeb36308833bdf795",
    },
    .{
        .name = "heapsort",
        .category = .compute,
        .wasm_filename = "heapsort.wasm",
        .expected_checksum = "0x534e3e2c2100c4e8",
    },
    .{
        .name = "base64",
        .category = .compute,
        .wasm_filename = "base64.wasm",
        .expected_checksum = "0xde2973d75d6978fe",
    },
    .{
        .name = "chacha20",
        .category = .compute,
        .wasm_filename = "chacha20.wasm",
        .expected_checksum = "0x465783a4916e5ef2",
    },
    .{
        .name = "keccak",
        .category = .compute,
        .wasm_filename = "keccak.wasm",
        .expected_checksum = "0x1498f4e9755d05a0",
    },
    .{
        .name = "nqueens",
        .category = .compute,
        .wasm_filename = "nqueens.wasm",
        .expected_checksum = "0x000000000005941c",
    },
    .{
        .name = "memmove",
        .category = .bulk_memory,
        .wasm_filename = "memmove.wasm",
        .expected_checksum = "0xda023177bd681334",
    },
    .{
        .name = "simd_vec",
        .category = .simd,
        .wasm_filename = "simd_vec.wasm",
        .expected_checksum = "0x4f8056cb86feb657",
        .opt_in_simd = true,
    },
};

pub const Options = struct {
    samples: usize = 5,
    warmup: usize = 1,
    filters: std.ArrayList([]const u8) = .empty,
    include_simd: bool = false,
    skip_compile: bool = false,
    skip_build: bool = false,
    wasmtime_path: ?[]const u8 = null,
    zwasm_path: ?[]const u8 = null,
    wamr_path: ?[]const u8 = null,
    wamrc_path: ?[]const u8 = null,
    fixtures_dir: ?[]const u8 = null,
    out_path: ?[]const u8 = null,
    json_path: ?[]const u8 = null,
    repo_root: ?[]const u8 = null,

    pub fn deinit(self: *Options, allocator: Allocator) void {
        self.filters.deinit(allocator);
    }
};

pub fn parseOptions(allocator: Allocator, args: []const []const u8) !Options {
    var result: Options = .{};
    errdefer result.deinit(allocator);

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const raw = args[i];
        if (std.mem.eql(u8, raw, "-h") or std.mem.eql(u8, raw, "--help")) return error.HelpRequested;
        if (std.mem.eql(u8, raw, "--include-simd")) {
            result.include_simd = true;
            continue;
        }
        if (std.mem.eql(u8, raw, "--skip-compile")) {
            result.skip_compile = true;
            continue;
        }
        if (std.mem.eql(u8, raw, "--skip-build")) {
            result.skip_build = true;
            continue;
        }

        const sep = std.mem.indexOfScalar(u8, raw, '=');
        const option = if (sep) |idx| raw[0..idx] else raw;
        const is_value_option =
            std.mem.eql(u8, option, "--samples") or
            std.mem.eql(u8, option, "--warmup") or
            std.mem.eql(u8, option, "--filter") or
            std.mem.eql(u8, option, "--wasmtime-path") or
            std.mem.eql(u8, option, "--zwasm-path") or
            std.mem.eql(u8, option, "--wamr-path") or
            std.mem.eql(u8, option, "--wamrc-path") or
            std.mem.eql(u8, option, "--fixtures-dir") or
            std.mem.eql(u8, option, "--out") or
            std.mem.eql(u8, option, "--json") or
            std.mem.eql(u8, option, "--repo-root");
        if (!is_value_option) return error.UnknownOption;

        const value = if (sep) |idx| raw[idx + 1 ..] else blk: {
            i += 1;
            if (i == args.len) return error.MissingOptionValue;
            break :blk args[i];
        };

        if (std.mem.eql(u8, option, "--samples")) {
            result.samples = std.fmt.parseInt(usize, value, 10) catch return error.InvalidInteger;
        } else if (std.mem.eql(u8, option, "--warmup")) {
            result.warmup = std.fmt.parseInt(usize, value, 10) catch return error.InvalidInteger;
        } else if (std.mem.eql(u8, option, "--filter")) {
            var parts = std.mem.splitScalar(u8, value, ',');
            var added: usize = 0;
            while (parts.next()) |part| {
                const trimmed = std.mem.trim(u8, part, " \t");
                if (trimmed.len == 0) continue;
                try result.filters.append(allocator, trimmed);
                added += 1;
            }
            if (added == 0) return error.EmptyFilter;
        } else if (std.mem.eql(u8, option, "--wasmtime-path")) {
            result.wasmtime_path = value;
        } else if (std.mem.eql(u8, option, "--zwasm-path")) {
            result.zwasm_path = value;
        } else if (std.mem.eql(u8, option, "--wamr-path")) {
            result.wamr_path = value;
        } else if (std.mem.eql(u8, option, "--wamrc-path")) {
            result.wamrc_path = value;
        } else if (std.mem.eql(u8, option, "--fixtures-dir")) {
            result.fixtures_dir = value;
        } else if (std.mem.eql(u8, option, "--out")) {
            if (value.len == 0) return error.MissingOptionValue;
            result.out_path = value;
        } else if (std.mem.eql(u8, option, "--json")) {
            if (value.len == 0) return error.MissingOptionValue;
            result.json_path = value;
        } else if (std.mem.eql(u8, option, "--repo-root")) {
            if (value.len == 0) return error.MissingOptionValue;
            result.repo_root = value;
        } else {
            return error.UnknownOption;
        }
    }

    if (result.samples == 0) return error.EmptyMeasurements;
    _ = std.math.add(usize, result.samples, result.warmup) catch return error.TooManyMeasurements;
    return result;
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    for (0..haystack.len - needle.len + 1) |i| {
        if (std.ascii.eqlIgnoreCase(haystack[i..][0..needle.len], needle)) return true;
    }
    return false;
}

pub fn matchesFixture(spec: FixtureSpec, include_simd: bool, filters: []const []const u8) bool {
    if (spec.opt_in_simd and !include_simd) return false;
    if (filters.len == 0) return true;
    for (filters) |pattern| {
        if (containsIgnoreCase(spec.name, pattern)) return true;
    }
    return false;
}

pub fn selectFixtures(
    allocator: Allocator,
    specs: []const FixtureSpec,
    include_simd: bool,
    filters: []const []const u8,
) ![]FixtureSpec {
    var selected: std.ArrayList(FixtureSpec) = .empty;
    errdefer selected.deinit(allocator);
    for (specs) |spec| {
        if (matchesFixture(spec, include_simd, filters)) {
            try selected.append(allocator, spec);
        }
    }
    return selected.toOwnedSlice(allocator);
}

pub const TimingSummary = struct {
    samples: usize,
    mean_ms: f64,
    median_ms: f64,
    p95_ms: f64,
    min_ms: f64,
    max_ms: f64,
    median_rss_bytes: ?u64 = null,
    max_rss_bytes: ?u64 = null,
};

fn p95Index(len: usize) !usize {
    if (len == 0) return error.EmptyMeasurements;
    const product = try std.math.mul(usize, len - 1, 19);
    var index = product / 20;
    const remainder = product % 20;
    if (remainder > 10 or (remainder == 10 and index % 2 != 0)) index += 1;
    return index;
}

pub fn summarizeDurations(
    allocator: Allocator,
    durations_ms: []const f64,
    rss_bytes: []const u64,
) !TimingSummary {
    const base = try benchmark_stats.summarize(allocator, durations_ms);
    const ordered = try allocator.dupe(f64, durations_ms);
    defer allocator.free(ordered);
    std.mem.sort(f64, ordered, {}, std.sort.asc(f64));
    const idx = try p95Index(ordered.len);

    var median_rss: ?u64 = null;
    var max_rss: ?u64 = null;
    if (rss_bytes.len > 0) {
        const rss_sorted = try allocator.dupe(u64, rss_bytes);
        defer allocator.free(rss_sorted);
        std.mem.sort(u64, rss_sorted, {}, std.sort.asc(u64));
        const mid = rss_sorted.len / 2;
        median_rss = if (rss_sorted.len % 2 == 0)
            rss_sorted[mid - 1] + (rss_sorted[mid] - rss_sorted[mid - 1]) / 2
        else
            rss_sorted[mid];
        max_rss = rss_sorted[rss_sorted.len - 1];
    }

    return .{
        .samples = base.runs,
        .mean_ms = base.mean,
        .median_ms = base.median,
        .p95_ms = ordered[idx],
        .min_ms = base.min,
        .max_ms = base.max,
        .median_rss_bytes = median_rss,
        .max_rss_bytes = max_rss,
    };
}

pub const RatioPair = struct {
    numerator: f64,
    denominator: f64,
};

pub fn computeGeomeanRatio(allocator: Allocator, pairs: []const RatioPair) !?f64 {
    if (pairs.len == 0) return null;
    var log_sum: ExactSum = .{};
    defer log_sum.deinit(allocator);
    for (pairs) |pair| {
        if (!std.math.isFinite(pair.numerator) or !std.math.isFinite(pair.denominator) or
            pair.numerator <= 0 or pair.denominator <= 0)
        {
            return error.InvalidMeasurement;
        }
        try log_sum.add(allocator, @log(pair.numerator / pair.denominator));
    }
    return @exp(log_sum.result() / @as(f64, @floatFromInt(pairs.len)));
}

pub fn parseChecksum(fixture_name: []const u8, stdout: []const u8) ![]const u8 {
    var lines = std.mem.splitScalar(u8, stdout, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (!std.mem.startsWith(u8, line, fixture_name)) continue;
        const rest = line[fixture_name.len..];
        const marker = " checksum=";
        if (!std.mem.startsWith(u8, rest, marker)) continue;
        const value = rest[marker.len..];
        if (value.len != 18 or !std.mem.startsWith(u8, value, "0x")) return error.InvalidChecksumFormat;
        for (value[2..]) |ch| {
            if (!std.ascii.isHex(ch)) return error.InvalidChecksumFormat;
        }
        return value;
    }
    return error.MissingChecksum;
}

pub fn verifyChecksum(fixture_name: []const u8, expected: []const u8, stdout: []const u8) ![]const u8 {
    const actual = try parseChecksum(fixture_name, stdout);
    if (!std.ascii.eqlIgnoreCase(actual, expected)) return error.ChecksumMismatch;
    return actual;
}

pub fn extractFailureTag(stderr: []const u8, stdout: []const u8) []const u8 {
    const sources = [_][]const u8{ stderr, stdout };
    const known = [_][]const u8{
        "UnsupportedV128",
        "UnboundVReg",
        "UnsupportedPlatform",
        "CoreCompileFailed",
        "OutOfBoundsMemoryAccess",
        "InvalidWasm",
    };
    for (sources) |text| {
        for (known) |tag| {
            if (std.mem.indexOf(u8, text, tag) != null) return tag;
        }
    }
    return "unsupported";
}

pub const CellStatus = enum {
    ok,
    unsupported,

    pub fn jsonName(self: CellStatus) []const u8 {
        return switch (self) {
            .ok => "ok",
            .unsupported => "unsupported",
        };
    }
};

pub const CompileResult = struct {
    fixture: []const u8,
    category: Category,
    wasm_bytes: u64,
    compiler_key: []const u8,
    compiler_label: []const u8,
    status: CellStatus,
    reason: ?[]const u8 = null,
    artifact_bytes: ?u64 = null,
    stats: ?TimingSummary = null,
};

pub const RunResult = struct {
    fixture: []const u8,
    category: Category,
    engine_key: []const u8,
    engine_label: []const u8,
    status: CellStatus,
    reason: ?[]const u8 = null,
    checksum: ?[]const u8 = null,
    stats: ?TimingSummary = null,
};

pub const GeomeanEntry = struct {
    key: []const u8,
    label: []const u8,
    numerator_engine: []const u8,
    denominator_engine: []const u8,
    fixture_count: usize,
    ratio: f64,
};

pub const EngineMeta = struct {
    key: []const u8,
    label: []const u8,
    binary_path: []const u8,
    version: []const u8,
};

pub const FixtureMeta = struct {
    name: []const u8,
    category: Category,
    wasm_bytes: u64,
    expected_checksum: ?[]const u8,
};

pub const HostInfo = struct {
    date: []const u8,
    os: []const u8,
    arch: []const u8,
    cpu_count: []const u8,
    cpu_model: []const u8,
};

pub const Report = struct {
    host: HostInfo,
    samples: usize,
    warmup: usize,
    include_simd: bool,
    skip_compile: bool,
    engines: []const EngineMeta,
    fixtures: []const FixtureMeta,
    compile_results: []const CompileResult,
    coldstart_results: []const RunResult,
    compute_results: []const RunResult,
    compile_geomeans: []const GeomeanEntry,
    compute_geomeans: []const GeomeanEntry,
};

const MeasuredRun = struct {
    term: std.process.Child.Term,
    stdout: []u8,
    stderr: []u8,
    elapsed_ns: u64,
    max_rss_bytes: ?u64,

    fn deinit(self: MeasuredRun, allocator: Allocator) void {
        allocator.free(self.stdout);
        allocator.free(self.stderr);
    }
};

fn pollChildWithRusage(child: *std.process.Child, io: std.Io) !?struct {
    term: std.process.Child.Term,
    max_rss_bytes: ?u64,
} {
    if (comptime builtin.os.tag == .linux or builtin.os.tag.isDarwin()) {
        var status: if (builtin.link_libc) c_int else i32 = undefined;
        var ru: std.posix.rusage = std.mem.zeroes(std.posix.rusage);
        const rc = std.posix.system.wait4(child.id.?, &status, std.posix.W.NOHANG, &ru);
        switch (std.posix.errno(rc)) {
            .SUCCESS => {},
            .INTR => return null,
            else => return error.ProcessWaitFailed,
        }
        if (rc == 0) return null;
        if (child.stdin) |file| file.close(io);
        if (child.stdout) |file| file.close(io);
        if (child.stderr) |file| file.close(io);
        child.stdin = null;
        child.stdout = null;
        child.stderr = null;
        child.id = null;

        const bits: u32 = @bitCast(status);
        const term: std.process.Child.Term = if (std.posix.W.IFEXITED(bits))
            .{ .exited = std.posix.W.EXITSTATUS(bits) }
        else if (std.posix.W.IFSIGNALED(bits))
            .{ .signal = std.posix.W.TERMSIG(bits) }
        else if (std.posix.W.IFSTOPPED(bits))
            .{ .stopped = std.posix.W.STOPSIG(bits) }
        else
            .{ .unknown = bits };

        const rss_bytes: ?u64 = if (ru.maxrss > 0) blk: {
            const raw: u64 = @intCast(ru.maxrss);
            break :blk if (comptime builtin.os.tag.isDarwin()) raw else raw * 1024;
        } else null;
        return .{ .term = term, .max_rss_bytes = rss_bytes };
    } else {
        const term = (try process_control.pollChild(child, io)) orelse return null;
        return .{ .term = term, .max_rss_bytes = null };
    }
}

fn runMeasured(
    allocator: Allocator,
    io: std.Io,
    cwd: []const u8,
    env: *const std.process.Environ.Map,
    args: []const []const u8,
    timeout_seconds: u32,
) !MeasuredRun {
    const start = std.Io.Clock.awake.now(io);
    var child = try std.process.spawn(io, .{
        .argv = args,
        .cwd = .{ .path = cwd },
        .environ_map = env,
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    defer if (child.id != null) {
        process_control.forceKill(&child) catch {};
        child.kill(io);
    };

    const deadline: std.Io.Timeout = .{
        .deadline = .fromNow(io, .{ .clock = .awake, .raw = .fromSeconds(timeout_seconds) }),
    };
    var buffer: std.Io.File.MultiReader.Buffer(2) = undefined;
    var reader: std.Io.File.MultiReader = undefined;
    reader.init(allocator, io, buffer.toStreams(), &.{ child.stdout.?, child.stderr.? });
    defer reader.deinit();

    while (reader.fill(4096, deadline)) |_| {
        if (reader.reader(0).buffered().len > 4 * 1024 * 1024) return error.StreamTooLong;
        if (reader.reader(1).buffered().len > 4 * 1024 * 1024) return error.StreamTooLong;
    } else |err| switch (err) {
        error.EndOfStream => {},
        else => return err,
    }
    try reader.checkAnyError();

    const reaped = while (true) {
        if (try pollChildWithRusage(&child, io)) |res| break res;
        if (deadline.deadline.durationFromNow(io).raw.nanoseconds <= 0) return error.Timeout;
        try io.sleep(.fromMilliseconds(1), .awake);
    };
    const elapsed_ns_signed = start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    const elapsed_ns: u64 = if (elapsed_ns_signed > 0) @intCast(elapsed_ns_signed) else 1;

    const stdout = try reader.toOwnedSlice(0);
    errdefer allocator.free(stdout);
    const stderr = try reader.toOwnedSlice(1);
    return .{
        .term = reaped.term,
        .stdout = stdout,
        .stderr = stderr,
        .elapsed_ns = elapsed_ns,
        .max_rss_bytes = reaped.max_rss_bytes,
    };
}

fn runRequired(
    allocator: Allocator,
    io: std.Io,
    cwd: []const u8,
    env: *const std.process.Environ.Map,
    args: []const []const u8,
    timeout_seconds: u32,
) !MeasuredRun {
    const res = try runMeasured(allocator, io, cwd, env, args, timeout_seconds);
    if (!res.term.success()) {
        std.debug.print("[bench-compute] command failed ({f}):", .{res.term});
        for (args) |arg| std.debug.print(" {s}", .{arg});
        std.debug.print("\n[bench-compute] --- stdout ---\n{s}\n[bench-compute] --- stderr ---\n{s}\n", .{ res.stdout, res.stderr });
        res.deinit(allocator);
        return error.BenchmarkCommandFailed;
    }
    return res;
}

fn probe(allocator: Allocator, io: std.Io, args: []const []const u8) !?[]u8 {
    const result = process_control.runTimed(allocator, io, .{ .argv = args }, 5) catch |err| switch (err) {
        error.FileNotFound, error.Timeout => return null,
        else => return err,
    };
    defer allocator.free(result.stderr);
    if (!result.term.success()) {
        allocator.free(result.stdout);
        return null;
    }
    return result.stdout;
}

fn probeVersion(allocator: Allocator, io: std.Io, exe: []const u8, flag: []const u8) ![]const u8 {
    const raw = (try probe(allocator, io, &.{ exe, flag })) orelse return "unknown";
    const first_end = std.mem.indexOfScalar(u8, raw, '\n') orelse raw.len;
    const trimmed = std.mem.trim(u8, raw[0..first_end], " \t\r\n");
    return if (trimmed.len == 0) "unknown" else trimmed;
}

fn collectHostInfo(allocator: Allocator, io: std.Io, env: *const std.process.Environ.Map) !HostInfo {
    const os_name = @tagName(builtin.os.tag);
    if (comptime builtin.os.tag == .windows) {
        const cpu_count = if (std.Thread.getCpuCount()) |c| try std.fmt.allocPrint(allocator, "{d}", .{c}) else |_| "?";
        return .{
            .date = "unknown-date",
            .os = os_name,
            .arch = env.get("PROCESSOR_ARCHITECTURE") orelse @tagName(builtin.cpu.arch),
            .cpu_count = cpu_count,
            .cpu_model = env.get("PROCESSOR_IDENTIFIER") orelse "unknown CPU",
        };
    }

    const date_raw = try probe(allocator, io, &.{ "date", "+%F" });
    const machine = try probe(allocator, io, &.{ "uname", "-m" });
    const cpus = try probe(allocator, io, &.{ "getconf", "_NPROCESSORS_ONLN" });
    var cpu_model: ?[]const u8 = null;

    if (comptime builtin.os.tag.isDarwin()) {
        if (try probe(allocator, io, &.{ "sysctl", "-n", "machdep.cpu.brand_string" })) |brand| {
            const text = std.mem.trim(u8, brand, " \t\r\n");
            if (text.len > 0) cpu_model = text;
        }
    } else if (try probe(allocator, io, &.{"lscpu"})) |output| {
        var lines = std.mem.splitScalar(u8, output, '\n');
        while (lines.next()) |line| {
            const prefix = "model name:";
            if (line.len >= prefix.len and std.ascii.eqlIgnoreCase(line[0..prefix.len], prefix)) {
                const text = std.mem.trim(u8, line[prefix.len..], " \t\r\n");
                if (text.len > 0) cpu_model = text;
                break;
            }
        }
    }
    if (cpu_model == null) {
        if (try probe(allocator, io, &.{ "uname", "-p" })) |proc| {
            const text = std.mem.trim(u8, proc, " \t\r\n");
            if (text.len > 0) cpu_model = text;
        }
    }

    const count_text = if (cpus) |v| std.mem.trim(u8, v, " \t\r\n") else "?";
    return .{
        .date = if (date_raw) |v| std.mem.trim(u8, v, " \t\r\n") else "unknown-date",
        .os = os_name,
        .arch = if (machine) |v| std.mem.trim(u8, v, " \t\r\n") else @tagName(builtin.cpu.arch),
        .cpu_count = if (count_text.len == 0) "?" else count_text,
        .cpu_model = cpu_model orelse "unknown CPU",
    };
}

fn findRepoRoot(allocator: Allocator, io: std.Io, requested: ?[]const u8) ![:0]u8 {
    const cwd = std.Io.Dir.cwd();
    var current = try cwd.realPathFileAlloc(io, requested orelse ".", allocator);
    errdefer allocator.free(current);
    while (true) {
        const marker = try std.fs.path.join(allocator, &.{ current, "build.zig.zon" });
        defer allocator.free(marker);
        if (cwd.access(io, marker, .{})) |_| {
            const fixture = try std.fs.path.join(allocator, &.{ current, "tests/benchmarks/compute/guest.zig" });
            defer allocator.free(fixture);
            if (cwd.access(io, fixture, .{})) |_| return current else |err| switch (err) {
                error.FileNotFound => {},
                else => return err,
            }
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }
        if (requested != null) return error.InvalidRepositoryRoot;
        const parent = std.fs.path.dirname(current) orelse return error.RepositoryRootNotFound;
        if (std.mem.eql(u8, current, parent)) return error.RepositoryRootNotFound;
        const next = try allocator.dupeSentinel(u8, parent, 0);
        allocator.free(current);
        current = next;
    }
}

fn findExecutableOnPath(
    allocator: Allocator,
    io: std.Io,
    env: *const std.process.Environ.Map,
    binary_name: []const u8,
) !?[]const u8 {
    const exe_name = if (comptime builtin.os.tag == .windows)
        try std.fmt.allocPrint(allocator, "{s}.exe", .{binary_name})
    else
        binary_name;
    defer if (comptime builtin.os.tag == .windows) allocator.free(exe_name);

    if (env.get("PATH")) |path| {
        var dirs = std.mem.splitScalar(u8, path, std.fs.path.delimiter);
        while (dirs.next()) |dir| {
            const candidate = try std.fs.path.join(allocator, &.{ if (dir.len == 0) "." else dir, exe_name });
            defer allocator.free(candidate);
            if (std.Io.Dir.cwd().access(io, candidate, .{ .execute = true })) |_| {
                const stat = try std.Io.Dir.cwd().statFile(io, candidate, .{});
                if (stat.kind != .directory) return try allocator.dupe(u8, candidate);
            } else |err| switch (err) {
                error.FileNotFound, error.AccessDenied, error.PermissionDenied => {},
                else => return err,
            }
        }
    }
    return null;
}

fn findWasmtime(
    allocator: Allocator,
    io: std.Io,
    env: *const std.process.Environ.Map,
    requested: ?[]const u8,
) !?[]const u8 {
    if (requested) |value| {
        if (value.len == 0) return null;
        try std.Io.Dir.cwd().access(io, value, .{});
        return value;
    }
    if (try findExecutableOnPath(allocator, io, env, "wasmtime")) |found| return found;
    if (env.get(if (comptime builtin.os.tag == .windows) "USERPROFILE" else "HOME")) |home| {
        const name = if (comptime builtin.os.tag == .windows) "wasmtime.exe" else "wasmtime";
        const candidate = try std.fs.path.join(allocator, &.{ home, ".wasmtime", "bin", name });
        defer allocator.free(candidate);
        if (std.Io.Dir.cwd().access(io, candidate, .{ .execute = true })) |_| {
            return try allocator.dupe(u8, candidate);
        } else |err| switch (err) {
            error.FileNotFound, error.AccessDenied, error.PermissionDenied => {},
            else => return err,
        }
    }
    return null;
}

fn findZwasm(
    allocator: Allocator,
    io: std.Io,
    env: *const std.process.Environ.Map,
    requested: ?[]const u8,
) !?[]const u8 {
    if (requested) |value| {
        if (value.len == 0) return null;
        try std.Io.Dir.cwd().access(io, value, .{});
        return value;
    }
    return findExecutableOnPath(allocator, io, env, "zwasm");
}

const ScratchDir = struct {
    root: std.Io.Dir,
    name: []const u8,
    path: []const u8,

    fn create(allocator: Allocator, io: std.Io, repo_root: []const u8) !ScratchDir {
        const cache = try std.fs.path.join(allocator, &.{ repo_root, ".zig-cache" });
        try std.Io.Dir.cwd().createDirPath(io, cache);
        const root = try std.Io.Dir.cwd().openDir(io, cache, .{});
        errdefer root.close(io);
        for (0..10) |_| {
            var random: [16]u8 = undefined;
            io.random(&random);
            const name = try std.fmt.allocPrint(allocator, "bench-compute-{s}", .{std.fmt.bytesToHex(random, .lower)});
            root.createDir(io, name, if (comptime builtin.os.tag == .windows) .default_dir else .fromMode(0o700)) catch |err| switch (err) {
                error.PathAlreadyExists => continue,
                else => return err,
            };
            errdefer root.deleteTree(io, name) catch {};
            return .{
                .root = root,
                .name = name,
                .path = try std.fs.path.join(allocator, &.{ cache, name }),
            };
        }
        return error.TemporaryNameCollisions;
    }

    fn destroy(self: ScratchDir, io: std.Io) !void {
        defer self.root.close(io);
        try self.root.deleteTree(io, self.name);
    }
};

fn appendFmt(allocator: Allocator, buf: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
    const s = try std.fmt.allocPrint(allocator, fmt, args);
    defer allocator.free(s);
    try buf.appendSlice(allocator, s);
}

fn formatMs(allocator: Allocator, ms: f64) ![]u8 {
    return if (ms >= 100.0) fixed(allocator, ms, 1) else fixed(allocator, ms, 2);
}

fn formatKiB(allocator: Allocator, bytes: u64) ![]u8 {
    return fixed(allocator, @as(f64, @floatFromInt(bytes)) / 1024.0, 1);
}

fn formatMiB(allocator: Allocator, bytes: u64) ![]u8 {
    return fixed(allocator, @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0), 1);
}

fn findRunCell(rows: []const RunResult, fixture: []const u8, engine_key: []const u8) ?RunResult {
    for (rows) |row| {
        if (std.mem.eql(u8, row.fixture, fixture) and std.mem.eql(u8, row.engine_key, engine_key)) {
            return row;
        }
    }
    return null;
}

fn buildGeomeanEntry(
    allocator: Allocator,
    rows: []const RunResult,
    key: []const u8,
    label: []const u8,
    num_engine: []const u8,
    den_engine: []const u8,
) !?GeomeanEntry {
    var pairs: std.ArrayList(RatioPair) = .empty;
    defer pairs.deinit(allocator);

    for (rows) |row| {
        if (!std.mem.eql(u8, row.engine_key, num_engine)) continue;
        if (row.status != .ok or row.stats == null) continue;
        const other = findRunCell(rows, row.fixture, den_engine) orelse continue;
        if (other.status != .ok or other.stats == null) continue;
        try pairs.append(allocator, .{
            .numerator = row.stats.?.median_ms,
            .denominator = other.stats.?.median_ms,
        });
    }
    const ratio = (try computeGeomeanRatio(allocator, pairs.items)) orelse return null;
    return .{
        .key = key,
        .label = label,
        .numerator_engine = num_engine,
        .denominator_engine = den_engine,
        .fixture_count = pairs.items.len,
        .ratio = ratio,
    };
}

fn buildCompileGeomeanEntry(
    allocator: Allocator,
    rows: []const CompileResult,
    key: []const u8,
    label: []const u8,
    num_compiler: []const u8,
    den_compiler: []const u8,
) !?GeomeanEntry {
    var pairs: std.ArrayList(RatioPair) = .empty;
    defer pairs.deinit(allocator);

    for (rows) |row| {
        if (!std.mem.eql(u8, row.compiler_key, num_compiler)) continue;
        if (row.status != .ok or row.stats == null) continue;
        for (rows) |other| {
            if (!std.mem.eql(u8, other.fixture, row.fixture)) continue;
            if (!std.mem.eql(u8, other.compiler_key, den_compiler)) continue;
            if (other.status != .ok or other.stats == null) continue;
            try pairs.append(allocator, .{
                .numerator = row.stats.?.median_ms,
                .denominator = other.stats.?.median_ms,
            });
            break;
        }
    }
    const ratio = (try computeGeomeanRatio(allocator, pairs.items)) orelse return null;
    return .{
        .key = key,
        .label = label,
        .numerator_engine = num_compiler,
        .denominator_engine = den_compiler,
        .fixture_count = pairs.items.len,
        .ratio = ratio,
    };
}

pub fn renderMarkdown(allocator: Allocator, report: *const Report) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try appendFmt(allocator, &out,
        \\# Pure-Zig Compute, Cold-Start, Bulk-Memory, and SIMD Benchmarks — {s}
        \\
        \\_Host: `{s}` `{s}` · {s} vCPU · `{s}`_
        \\_Config: samples={d}, warmup={d}, include_simd={s}, skip_compile={s}_
        \\
        \\### Engines
        \\
    , .{
        report.host.date,
        report.host.os,
        report.host.arch,
        report.host.cpu_count,
        report.host.cpu_model,
        report.samples,
        report.warmup,
        if (report.include_simd) "true" else "false",
        if (report.skip_compile) "true" else "false",
    });

    for (report.engines) |eng| {
        try appendFmt(allocator, &out, "- **{s}** (`{s}`): `{s}`\n", .{ eng.label, eng.key, eng.version });
    }
    try out.append(allocator, '\n');

    if (report.compile_results.len > 0) {
        try out.appendSlice(allocator,
            \\## Compile Latency & Artifact Size
            \\
            \\| Fixture | `.wasm` | Compiler | Median | p95 | Min–Max | `.cwasm` | Peak RSS | Status |
            \\|---|---:|---|---:|---:|---|---:|---:|---|
            \\
        );
        for (report.compile_results) |row| {
            const wasm_kb = try formatKiB(allocator, row.wasm_bytes);
            defer allocator.free(wasm_kb);
            if (row.status == .ok and row.stats != null) {
                const st = row.stats.?;
                const med = try formatMs(allocator, st.median_ms);
                defer allocator.free(med);
                const p95 = try formatMs(allocator, st.p95_ms);
                defer allocator.free(p95);
                const min_s = try formatMs(allocator, st.min_ms);
                defer allocator.free(min_s);
                const max_s = try formatMs(allocator, st.max_ms);
                defer allocator.free(max_s);
                const art_str = if (row.artifact_bytes) |b| blk: {
                    const kb = try formatKiB(allocator, b);
                    defer allocator.free(kb);
                    break :blk try std.fmt.allocPrint(allocator, "{s} KiB", .{kb});
                } else try allocator.dupe(u8, "n/a");
                defer allocator.free(art_str);
                const rss_str = if (st.median_rss_bytes) |b| blk: {
                    const mib = try formatMiB(allocator, b);
                    defer allocator.free(mib);
                    break :blk try std.fmt.allocPrint(allocator, "{s} MiB", .{mib});
                } else try allocator.dupe(u8, "n/a");
                defer allocator.free(rss_str);
                try appendFmt(allocator, &out, "| `{s}` | {s} KiB | {s} | {s} ms | {s} ms | {s}–{s} ms | {s} | {s} | ok |\n", .{
                    row.fixture, wasm_kb, row.compiler_label, med, p95, min_s, max_s, art_str, rss_str,
                });
            } else {
                try appendFmt(allocator, &out, "| `{s}` | {s} KiB | {s} | — | — | — | — | — | unsupported (`{s}`) |\n", .{
                    row.fixture, wasm_kb, row.compiler_label, row.reason orelse "unsupported",
                });
            }
        }
        try out.append(allocator, '\n');

        if (report.compile_geomeans.len > 0) {
            try out.appendSlice(allocator,
                \\### Compile Latency Geomean Ratios
                \\
                \\| Comparison | Fixtures | Geomean Ratio |
                \\|---|---:|---:|
                \\
            );
            for (report.compile_geomeans) |gm| {
                const ratio_s = try fixed(allocator, gm.ratio, 2);
                defer allocator.free(ratio_s);
                try appendFmt(allocator, &out, "| {s} | {d} | {s}x |\n", .{ gm.label, gm.fixture_count, ratio_s });
            }
            try out.append(allocator, '\n');
        }
    }

    if (report.coldstart_results.len > 0) {
        try out.appendSlice(allocator,
            \\## Cold-Start Wall Time & Peak RSS
            \\
            \\| Fixture | Engine | Median | p95 | Min–Max | Peak RSS | Checksum |
            \\|---|---|---:|---:|---|---:|---|
            \\
        );
        for (report.coldstart_results) |row| {
            if (row.status == .ok and row.stats != null) {
                const st = row.stats.?;
                const med = try formatMs(allocator, st.median_ms);
                defer allocator.free(med);
                const p95 = try formatMs(allocator, st.p95_ms);
                defer allocator.free(p95);
                const min_s = try formatMs(allocator, st.min_ms);
                defer allocator.free(min_s);
                const max_s = try formatMs(allocator, st.max_ms);
                defer allocator.free(max_s);
                const rss_str = if (st.median_rss_bytes) |b| blk: {
                    const mib = try formatMiB(allocator, b);
                    defer allocator.free(mib);
                    break :blk try std.fmt.allocPrint(allocator, "{s} MiB", .{mib});
                } else try allocator.dupe(u8, "n/a");
                defer allocator.free(rss_str);
                const csum = if (row.checksum) |c|
                    try std.fmt.allocPrint(allocator, "`{s}`", .{c})
                else
                    try allocator.dupe(u8, "—");
                defer allocator.free(csum);
                try appendFmt(allocator, &out, "| `{s}` | {s} | {s} ms | {s} ms | {s}–{s} ms | {s} | {s} |\n", .{
                    row.fixture, row.engine_label, med, p95, min_s, max_s, rss_str, csum,
                });
            } else {
                try appendFmt(allocator, &out, "| `{s}` | {s} | — | — | — | — | unsupported (`{s}`) |\n", .{
                    row.fixture, row.engine_label, row.reason orelse "unsupported",
                });
            }
        }
        try out.append(allocator, '\n');
    }

    if (report.compute_results.len > 0) {
        try out.appendSlice(allocator,
            \\## Steady-State Compute, Bulk-Memory, & SIMD (Median / p95 ms)
            \\
            \\| Fixture | Category |
        );
        for (report.engines) |eng| {
            try appendFmt(allocator, &out, " {s} |", .{eng.label});
        }
        try out.appendSlice(allocator, " Checksum |\n|---|---|");
        for (report.engines) |_| {
            try out.appendSlice(allocator, "---:|");
        }
        try out.appendSlice(allocator, "---|\n");

        for (report.fixtures) |fix| {
            if (fix.category == .coldstart) continue;
            try appendFmt(allocator, &out, "| `{s}` | {s} |", .{ fix.name, fix.category.label() });
            var verified_csum: ?[]const u8 = fix.expected_checksum;
            for (report.engines) |eng| {
                if (findRunCell(report.compute_results, fix.name, eng.key)) |cell| {
                    if (cell.status == .ok and cell.stats != null) {
                        const st = cell.stats.?;
                        const med = try formatMs(allocator, st.median_ms);
                        defer allocator.free(med);
                        const p95 = try formatMs(allocator, st.p95_ms);
                        defer allocator.free(p95);
                        if (cell.checksum) |c| verified_csum = c;
                        try appendFmt(allocator, &out, " {s} ({s}) |", .{ med, p95 });
                    } else {
                        try appendFmt(allocator, &out, " `{s}` |", .{cell.reason orelse "unsupported"});
                    }
                } else {
                    try out.appendSlice(allocator, " — |");
                }
            }
            if (verified_csum) |c| {
                try appendFmt(allocator, &out, " `{s}` |\n", .{c});
            } else {
                try out.appendSlice(allocator, " — |\n");
            }
        }
        try out.append(allocator, '\n');

        if (report.compute_geomeans.len > 0) {
            try out.appendSlice(allocator,
                \\### Steady-State Geomean Ratios
                \\
                \\| Comparison | Shared Fixtures | Geomean Ratio |
                \\|---|---:|---:|
                \\
            );
            for (report.compute_geomeans) |gm| {
                const ratio_s = try fixed(allocator, gm.ratio, 2);
                defer allocator.free(ratio_s);
                try appendFmt(allocator, &out, "| {s} | {d} | {s}x |\n", .{ gm.label, gm.fixture_count, ratio_s });
            }
            try out.append(allocator, '\n');
        }
    }

    return out.toOwnedSlice(allocator);
}

fn timingToJson(allocator: Allocator, st: TimingSummary) !std.json.Value {
    var obj: std.json.ObjectMap = .empty;
    try obj.put(allocator, "samples", .{ .integer = @intCast(st.samples) });
    try obj.put(allocator, "mean_ms", .{ .float = st.mean_ms });
    try obj.put(allocator, "median_ms", .{ .float = st.median_ms });
    try obj.put(allocator, "p95_ms", .{ .float = st.p95_ms });
    try obj.put(allocator, "min_ms", .{ .float = st.min_ms });
    try obj.put(allocator, "max_ms", .{ .float = st.max_ms });
    try obj.put(allocator, "median_rss_bytes", if (st.median_rss_bytes) |v| .{ .integer = @intCast(v) } else .null);
    try obj.put(allocator, "max_rss_bytes", if (st.max_rss_bytes) |v| .{ .integer = @intCast(v) } else .null);
    return .{ .object = obj };
}

fn runRowsToJson(allocator: Allocator, rows: []const RunResult) !std.json.Value {
    var arr: std.json.Array = .init(allocator);
    for (rows) |row| {
        var obj: std.json.ObjectMap = .empty;
        try obj.put(allocator, "fixture", .{ .string = row.fixture });
        try obj.put(allocator, "category", .{ .string = row.category.jsonName() });
        try obj.put(allocator, "engine_key", .{ .string = row.engine_key });
        try obj.put(allocator, "engine_label", .{ .string = row.engine_label });
        try obj.put(allocator, "status", .{ .string = row.status.jsonName() });
        try obj.put(allocator, "reason", if (row.reason) |r| .{ .string = r } else .null);
        try obj.put(allocator, "checksum", if (row.checksum) |c| .{ .string = c } else .null);
        try obj.put(allocator, "stats", if (row.stats) |st| try timingToJson(allocator, st) else .null);
        try arr.append(.{ .object = obj });
    }
    return .{ .array = arr };
}

fn geomeansToJson(allocator: Allocator, entries: []const GeomeanEntry) !std.json.Value {
    var arr: std.json.Array = .init(allocator);
    for (entries) |gm| {
        var obj: std.json.ObjectMap = .empty;
        try obj.put(allocator, "key", .{ .string = gm.key });
        try obj.put(allocator, "label", .{ .string = gm.label });
        try obj.put(allocator, "numerator_engine", .{ .string = gm.numerator_engine });
        try obj.put(allocator, "denominator_engine", .{ .string = gm.denominator_engine });
        try obj.put(allocator, "fixture_count", .{ .integer = @intCast(gm.fixture_count) });
        try obj.put(allocator, "ratio", .{ .float = gm.ratio });
        try arr.append(.{ .object = obj });
    }
    return .{ .array = arr };
}

pub fn renderJson(allocator: Allocator, report: *const Report) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var root: std.json.ObjectMap = .empty;
    try root.put(a, "schema_version", .{ .integer = 1 });
    try root.put(a, "kind", .{ .string = "wamr-compute-benchmark" });

    var host_obj: std.json.ObjectMap = .empty;
    try host_obj.put(a, "date", .{ .string = report.host.date });
    try host_obj.put(a, "os", .{ .string = report.host.os });
    try host_obj.put(a, "arch", .{ .string = report.host.arch });
    try host_obj.put(a, "cpu_count", .{ .string = report.host.cpu_count });
    try host_obj.put(a, "cpu_model", .{ .string = report.host.cpu_model });
    try root.put(a, "host", .{ .object = host_obj });

    var cfg_obj: std.json.ObjectMap = .empty;
    try cfg_obj.put(a, "samples", .{ .integer = @intCast(report.samples) });
    try cfg_obj.put(a, "warmup", .{ .integer = @intCast(report.warmup) });
    try cfg_obj.put(a, "include_simd", .{ .bool = report.include_simd });
    try cfg_obj.put(a, "skip_compile", .{ .bool = report.skip_compile });
    try root.put(a, "config", .{ .object = cfg_obj });

    var engines_arr: std.json.Array = .init(a);
    for (report.engines) |eng| {
        var obj: std.json.ObjectMap = .empty;
        try obj.put(a, "key", .{ .string = eng.key });
        try obj.put(a, "label", .{ .string = eng.label });
        try obj.put(a, "binary_path", .{ .string = eng.binary_path });
        try obj.put(a, "version", .{ .string = eng.version });
        try engines_arr.append(.{ .object = obj });
    }
    try root.put(a, "engines", .{ .array = engines_arr });

    var fixtures_arr: std.json.Array = .init(a);
    for (report.fixtures) |fix| {
        var obj: std.json.ObjectMap = .empty;
        try obj.put(a, "name", .{ .string = fix.name });
        try obj.put(a, "category", .{ .string = fix.category.jsonName() });
        try obj.put(a, "wasm_bytes", .{ .integer = @intCast(fix.wasm_bytes) });
        try obj.put(a, "expected_checksum", if (fix.expected_checksum) |c| .{ .string = c } else .null);
        try fixtures_arr.append(.{ .object = obj });
    }
    try root.put(a, "fixtures", .{ .array = fixtures_arr });

    var compile_arr: std.json.Array = .init(a);
    for (report.compile_results) |row| {
        var obj: std.json.ObjectMap = .empty;
        try obj.put(a, "fixture", .{ .string = row.fixture });
        try obj.put(a, "category", .{ .string = row.category.jsonName() });
        try obj.put(a, "wasm_bytes", .{ .integer = @intCast(row.wasm_bytes) });
        try obj.put(a, "compiler_key", .{ .string = row.compiler_key });
        try obj.put(a, "compiler_label", .{ .string = row.compiler_label });
        try obj.put(a, "status", .{ .string = row.status.jsonName() });
        try obj.put(a, "reason", if (row.reason) |r| .{ .string = r } else .null);
        try obj.put(a, "artifact_bytes", if (row.artifact_bytes) |b| .{ .integer = @intCast(b) } else .null);
        try obj.put(a, "stats", if (row.stats) |st| try timingToJson(a, st) else .null);
        try compile_arr.append(.{ .object = obj });
    }
    try root.put(a, "compile", .{ .array = compile_arr });
    try root.put(a, "coldstart", try runRowsToJson(a, report.coldstart_results));
    try root.put(a, "compute", try runRowsToJson(a, report.compute_results));

    var gm_obj: std.json.ObjectMap = .empty;
    try gm_obj.put(a, "compile", try geomeansToJson(a, report.compile_geomeans));
    try gm_obj.put(a, "compute", try geomeansToJson(a, report.compute_geomeans));
    try root.put(a, "geomean_ratios", .{ .object = gm_obj });

    const body = try std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = root }, .{ .whitespace = .indent_2 });
    defer allocator.free(body);
    return std.mem.concat(allocator, u8, &.{ body, "\n" });
}

fn measureCompile(
    allocator: Allocator,
    gpa: Allocator,
    io: std.Io,
    cwd_path: []const u8,
    env: *const std.process.Environ.Map,
    spec: FixtureSpec,
    wasm_bytes: u64,
    compiler_key: []const u8,
    compiler_label: []const u8,
    argv: []const []const u8,
    out_artifact: []const u8,
    samples: usize,
    warmup: usize,
) !CompileResult {
    var durations = try gpa.alloc(f64, samples);
    defer gpa.free(durations);
    var rss_list: std.ArrayList(u64) = .empty;
    defer rss_list.deinit(gpa);

    for (0..samples + warmup) |iter| {
        const res = try runMeasured(gpa, io, cwd_path, env, argv, 120);
        defer res.deinit(gpa);
        if (!res.term.success()) {
            if (spec.opt_in_simd) {
                const tag = extractFailureTag(res.stderr, res.stdout);
                return .{
                    .fixture = spec.name,
                    .category = spec.category,
                    .wasm_bytes = wasm_bytes,
                    .compiler_key = compiler_key,
                    .compiler_label = compiler_label,
                    .status = .unsupported,
                    .reason = try allocator.dupe(u8, tag),
                };
            }
            std.debug.print("[bench-compute] compile failed for {s} ({s}):\n{s}\n{s}\n", .{
                spec.name, compiler_label, res.stdout, res.stderr,
            });
            return error.BenchmarkCommandFailed;
        }
        if (iter >= warmup) {
            durations[iter - warmup] = @as(f64, @floatFromInt(res.elapsed_ns)) / 1_000_000.0;
            if (res.max_rss_bytes) |rss| try rss_list.append(gpa, rss);
        }
    }

    const stat = try std.Io.Dir.cwd().statFile(io, out_artifact, .{});
    const summary = try summarizeDurations(gpa, durations, rss_list.items);
    return .{
        .fixture = spec.name,
        .category = spec.category,
        .wasm_bytes = wasm_bytes,
        .compiler_key = compiler_key,
        .compiler_label = compiler_label,
        .status = .ok,
        .artifact_bytes = stat.size,
        .stats = summary,
    };
}

fn measureExecution(
    allocator: Allocator,
    gpa: Allocator,
    io: std.Io,
    cwd_path: []const u8,
    env: *const std.process.Environ.Map,
    spec: FixtureSpec,
    engine_key: []const u8,
    engine_label: []const u8,
    argv: []const []const u8,
    samples: usize,
    warmup: usize,
) !RunResult {
    var durations = try gpa.alloc(f64, samples);
    defer gpa.free(durations);
    var rss_list: std.ArrayList(u64) = .empty;
    defer rss_list.deinit(gpa);
    var observed_checksum: ?[]const u8 = null;

    for (0..samples + warmup) |iter| {
        const res = try runMeasured(gpa, io, cwd_path, env, argv, 180);
        defer res.deinit(gpa);
        if (!res.term.success()) {
            if (spec.opt_in_simd) {
                const tag = extractFailureTag(res.stderr, res.stdout);
                return .{
                    .fixture = spec.name,
                    .category = spec.category,
                    .engine_key = engine_key,
                    .engine_label = engine_label,
                    .status = .unsupported,
                    .reason = try allocator.dupe(u8, tag),
                };
            }
            std.debug.print("[bench-compute] run failed for {s} ({s}):\n{s}\n{s}\n", .{
                spec.name, engine_label, res.stdout, res.stderr,
            });
            return error.BenchmarkCommandFailed;
        }
        if (spec.expected_checksum) |expected| {
            const actual = verifyChecksum(spec.name, expected, res.stdout) catch |err| {
                std.debug.print("[bench-compute] checksum verification failed for {s} ({s}): {s}\n  expected: {s}\n  stdout:   {s}\n", .{
                    spec.name, engine_label, @errorName(err), expected, res.stdout,
                });
                return err;
            };
            if (observed_checksum == null) observed_checksum = try allocator.dupe(u8, actual);
        }
        if (iter >= warmup) {
            durations[iter - warmup] = @as(f64, @floatFromInt(res.elapsed_ns)) / 1_000_000.0;
            if (res.max_rss_bytes) |rss| try rss_list.append(gpa, rss);
        }
    }

    const summary = try summarizeDurations(gpa, durations, rss_list.items);
    return .{
        .fixture = spec.name,
        .category = spec.category,
        .engine_key = engine_key,
        .engine_label = engine_label,
        .status = .ok,
        .checksum = observed_checksum,
        .stats = summary,
    };
}

fn precompileOnce(
    allocator: Allocator,
    gpa: Allocator,
    io: std.Io,
    cwd_path: []const u8,
    env: *const std.process.Environ.Map,
    spec: FixtureSpec,
    argv: []const []const u8,
) !?[]const u8 {
    const res = try runMeasured(gpa, io, cwd_path, env, argv, 120);
    defer res.deinit(gpa);
    if (!res.term.success()) {
        if (spec.opt_in_simd) {
            return try allocator.dupe(u8, extractFailureTag(res.stderr, res.stdout));
        }
        std.debug.print("[bench-compute] precompile failed for {s}:\n{s}\n{s}\n", .{
            spec.name, res.stdout, res.stderr,
        });
        return error.BenchmarkCommandFailed;
    }
    return null;
}

fn benchmark(init: std.process.Init, options: Options) !void {
    const allocator = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;
    const cwd = std.Io.Dir.cwd();

    const root = try findRepoRoot(allocator, io, options.repo_root);
    const selected = try selectFixtures(allocator, &builtin_fixtures, options.include_simd, options.filters.items);
    if (selected.len == 0) return error.NoMatchingFixtures;

    var base_env = try init.environ_map.clone(allocator);
    defer base_env.deinit();
    _ = base_env.swapRemove("WAMR_JIT_FULL_OPT");
    _ = base_env.swapRemove("ZIG_LOCAL_CACHE_DIR");

    var full_jit_env = try base_env.clone(allocator);
    defer full_jit_env.deinit();
    try full_jit_env.put("WAMR_JIT_FULL_OPT", "1");

    const ext = if (comptime builtin.os.tag == .windows) ".exe" else "";
    const fixtures_dir = options.fixtures_dir orelse try std.fs.path.join(allocator, &.{ root, "zig-out", "bench-compute" });

    var wamr_path: []const u8 = undefined;
    var wamrc_path: []const u8 = undefined;

    if (options.wamr_path != null and options.wamrc_path != null) {
        wamr_path = options.wamr_path.?;
        wamrc_path = options.wamrc_path.?;
    } else if (options.skip_build) {
        wamr_path = options.wamr_path orelse try std.fmt.allocPrint(allocator, "{s}/zig-out/bin/wamr{s}", .{ root, ext });
        wamrc_path = options.wamrc_path orelse try std.fmt.allocPrint(allocator, "{s}/zig-out/bin/wamrc{s}", .{ root, ext });
    } else {
        // Build wamr + wamrc with -Djit=true -Doptimize=fast into a dedicated
        // prefix and cache directory under .zig-cache so nested invocation from
        // `zig build bench-compute` never contends on the outer build cache or
        // overwrites a developer's Debug zig-out/bin/wamr.
        const fast_prefix = try std.fs.path.join(allocator, &.{ root, ".zig-cache", "bench-compute-fast" });
        const fast_cache = try std.fs.path.join(allocator, &.{ root, ".zig-cache", "bench-compute-zig-cache" });
        try cwd.createDirPath(io, fast_prefix);
        try cwd.createDirPath(io, fast_cache);
        std.debug.print("[bench-compute] building wamr/wamrc (-Djit=true -Doptimize=fast) in {s}\n", .{fast_prefix});
        const build_res = try runRequired(gpa, io, root, &base_env, &.{
            "zig",         "build",
            "-Djit=true",  "-Doptimize=fast",
            "--cache-dir", fast_cache,
            "--prefix",    fast_prefix,
        }, 600);
        build_res.deinit(gpa);
        wamr_path = options.wamr_path orelse try std.fmt.allocPrint(allocator, "{s}/bin/wamr{s}", .{ fast_prefix, ext });
        wamrc_path = options.wamrc_path orelse try std.fmt.allocPrint(allocator, "{s}/bin/wamrc{s}", .{ fast_prefix, ext });

        if (options.fixtures_dir == null) {
            const probe_fixture = try std.fs.path.join(allocator, &.{ fixtures_dir, "small_fib.wasm" });
            cwd.access(io, probe_fixture, .{}) catch {
                std.debug.print("[bench-compute] building guest wasm32-wasi fixtures...\n", .{});
                const fix_res = try runRequired(gpa, io, root, &base_env, &.{
                    "zig", "build", "build-bench-compute", "--cache-dir", fast_cache,
                }, 300);
                fix_res.deinit(gpa);
            };
        }
    }

    try cwd.access(io, wamr_path, .{});
    try cwd.access(io, wamrc_path, .{});
    wamr_path = try cwd.realPathFileAlloc(io, wamr_path, allocator);
    wamrc_path = try cwd.realPathFileAlloc(io, wamrc_path, allocator);
    const abs_fixtures_dir = try cwd.realPathFileAlloc(io, fixtures_dir, allocator);

    const raw_wasmtime_path = try findWasmtime(allocator, io, &base_env, options.wasmtime_path);
    const wasmtime_path: ?[]const u8 = if (raw_wasmtime_path) |p| try cwd.realPathFileAlloc(io, p, allocator) else null;
    const raw_zwasm_path = try findZwasm(allocator, io, &base_env, options.zwasm_path);
    const zwasm_path: ?[]const u8 = if (raw_zwasm_path) |p| try cwd.realPathFileAlloc(io, p, allocator) else null;
    if (wasmtime_path == null) {
        std.debug.print("[bench-compute] info: wasmtime not found; omitting wasmtime columns\n", .{});
    }
    if (zwasm_path == null) {
        std.debug.print("[bench-compute] info: zwasm not found; omitting zwasm columns\n", .{});
    }

    const wamr_ver = try probeVersion(allocator, io, wamr_path, "--version");
    const wasmtime_ver = if (wasmtime_path) |p| try probeVersion(allocator, io, p, "--version") else "";
    const zwasm_ver = if (zwasm_path) |p| try probeVersion(allocator, io, p, "--version") else "";

    var engines: std.ArrayList(EngineMeta) = .empty;
    try engines.append(allocator, .{ .key = "wamr_aot", .label = "wamr AOT", .binary_path = wamr_path, .version = wamr_ver });
    try engines.append(allocator, .{ .key = "wamr_jit_fast", .label = "wamr JIT .fast", .binary_path = wamr_path, .version = wamr_ver });
    try engines.append(allocator, .{ .key = "wamr_jit_full", .label = "wamr JIT .full", .binary_path = wamr_path, .version = wamr_ver });
    if (wasmtime_path) |p| {
        try engines.append(allocator, .{ .key = "wasmtime_aot", .label = "wasmtime AOT", .binary_path = p, .version = wasmtime_ver });
        try engines.append(allocator, .{ .key = "wasmtime_jit", .label = "wasmtime JIT", .binary_path = p, .version = wasmtime_ver });
    }
    if (zwasm_path) |p| {
        try engines.append(allocator, .{ .key = "zwasm_aot", .label = "zwasm AOT", .binary_path = p, .version = zwasm_ver });
        try engines.append(allocator, .{ .key = "zwasm_jit", .label = "zwasm JIT", .binary_path = p, .version = zwasm_ver });
    }

    const scratch = try ScratchDir.create(allocator, io, root);
    var cleanup_pending = true;
    defer if (cleanup_pending) scratch.destroy(io) catch |err| {
        std.debug.print("[bench-compute] cleanup failed: {s}\n", .{@errorName(err)});
    };

    var fixture_metas: std.ArrayList(FixtureMeta) = .empty;
    var compile_results: std.ArrayList(CompileResult) = .empty;
    var coldstart_results: std.ArrayList(RunResult) = .empty;
    var compute_results: std.ArrayList(RunResult) = .empty;

    for (selected) |spec| {
        const wasm_path = if (spec.repo_relative_wasm) |rel|
            try std.fs.path.join(allocator, &.{ root, rel })
        else
            try std.fs.path.join(allocator, &.{ abs_fixtures_dir, spec.wasm_filename });

        const stat = cwd.statFile(io, wasm_path, .{}) catch |err| {
            if (spec.repo_relative_wasm != null and err == error.FileNotFound) {
                std.debug.print("[bench-compute] info: optional fixture {s} not found; skipping\n", .{wasm_path});
                continue;
            }
            std.debug.print("[bench-compute] missing fixture {s} (run `zig build build-bench-compute` first)\n", .{wasm_path});
            return err;
        };
        try fixture_metas.append(allocator, .{
            .name = spec.name,
            .category = spec.category,
            .wasm_bytes = stat.size,
            .expected_checksum = spec.expected_checksum,
        });

        const wamr_cwasm = try std.fmt.allocPrint(allocator, "{s}/{s}.wamr.cwasm", .{ scratch.path, spec.name });
        const wamr_o0_cwasm = try std.fmt.allocPrint(allocator, "{s}/{s}.wamr.O0.cwasm", .{ scratch.path, spec.name });
        const wt_cwasm = try std.fmt.allocPrint(allocator, "{s}/{s}.wt.cwasm", .{ scratch.path, spec.name });
        const zw_cwasm = try std.fmt.allocPrint(allocator, "{s}/{s}.zwasm.cwasm", .{ scratch.path, spec.name });

        var wamr_aot_unsupported: ?[]const u8 = null;
        var wt_aot_unsupported: ?[]const u8 = null;
        var zw_aot_unsupported: ?[]const u8 = null;

        if (!options.skip_compile) {
            std.debug.print("[bench-compute] compile {s} ({d} B)...\n", .{ spec.name, stat.size });
            const wamr_c = try measureCompile(
                allocator,
                gpa,
                io,
                scratch.path,
                &base_env,
                spec,
                stat.size,
                "wamrc",
                "wamrc compile",
                &.{ wamrc_path, "compile", wasm_path, "-o", wamr_cwasm },
                wamr_cwasm,
                options.samples,
                options.warmup,
            );
            if (wamr_c.status == .unsupported) wamr_aot_unsupported = wamr_c.reason;
            try compile_results.append(allocator, wamr_c);

            const wamr_o0_c = try measureCompile(
                allocator,
                gpa,
                io,
                scratch.path,
                &base_env,
                spec,
                stat.size,
                "wamrc_o0",
                "wamrc compile -O0",
                &.{ wamrc_path, "compile", "-O0", wasm_path, "-o", wamr_o0_cwasm },
                wamr_o0_cwasm,
                options.samples,
                options.warmup,
            );
            try compile_results.append(allocator, wamr_o0_c);

            if (wasmtime_path) |wt| {
                const wt_c = try measureCompile(
                    allocator,
                    gpa,
                    io,
                    scratch.path,
                    &base_env,
                    spec,
                    stat.size,
                    "wasmtime",
                    "wasmtime compile",
                    &.{ wt, "compile", "-o", wt_cwasm, wasm_path },
                    wt_cwasm,
                    options.samples,
                    options.warmup,
                );
                if (wt_c.status == .unsupported) wt_aot_unsupported = wt_c.reason;
                try compile_results.append(allocator, wt_c);
            }
            if (zwasm_path) |zw| {
                const zw_c = try measureCompile(
                    allocator,
                    gpa,
                    io,
                    scratch.path,
                    &base_env,
                    spec,
                    stat.size,
                    "zwasm",
                    "zwasm compile",
                    &.{ zw, "compile", wasm_path, "-o", zw_cwasm },
                    zw_cwasm,
                    options.samples,
                    options.warmup,
                );
                if (zw_c.status == .unsupported) zw_aot_unsupported = zw_c.reason;
                try compile_results.append(allocator, zw_c);
            }
        } else {
            wamr_aot_unsupported = try precompileOnce(allocator, gpa, io, scratch.path, &base_env, spec, &.{
                wamrc_path, "compile", wasm_path, "-o", wamr_cwasm,
            });
            if (wasmtime_path) |wt| {
                wt_aot_unsupported = try precompileOnce(allocator, gpa, io, scratch.path, &base_env, spec, &.{
                    wt, "compile", "-o", wt_cwasm, wasm_path,
                });
            }
            if (zwasm_path) |zw| {
                zw_aot_unsupported = try precompileOnce(allocator, gpa, io, scratch.path, &base_env, spec, &.{
                    zw, "compile", wasm_path, "-o", zw_cwasm,
                });
            }
        }

        const target_list = if (spec.category == .coldstart) &coldstart_results else &compute_results;
        std.debug.print("[bench-compute] run {s} ({s}, {d} samples)...\n", .{
            spec.name, spec.category.label(), options.samples,
        });

        // 1. wamr AOT
        if (wamr_aot_unsupported) |reason| {
            try target_list.append(allocator, .{
                .fixture = spec.name,
                .category = spec.category,
                .engine_key = "wamr_aot",
                .engine_label = "wamr AOT",
                .status = .unsupported,
                .reason = reason,
            });
        } else {
            try target_list.append(allocator, try measureExecution(
                allocator,
                gpa,
                io,
                scratch.path,
                &base_env,
                spec,
                "wamr_aot",
                "wamr AOT",
                &.{ wamr_path, "run", wamr_cwasm },
                options.samples,
                options.warmup,
            ));
        }

        // 2. wamr JIT .fast
        try target_list.append(allocator, try measureExecution(
            allocator,
            gpa,
            io,
            scratch.path,
            &base_env,
            spec,
            "wamr_jit_fast",
            "wamr JIT .fast",
            &.{ wamr_path, "run", wasm_path },
            options.samples,
            options.warmup,
        ));

        // 3. wamr JIT .full (WAMR_JIT_FULL_OPT=1)
        try target_list.append(allocator, try measureExecution(
            allocator,
            gpa,
            io,
            scratch.path,
            &full_jit_env,
            spec,
            "wamr_jit_full",
            "wamr JIT .full",
            &.{ wamr_path, "run", wasm_path },
            options.samples,
            options.warmup,
        ));

        // 4. Optional wasmtime AOT & JIT
        if (wasmtime_path) |wt| {
            if (wt_aot_unsupported) |reason| {
                try target_list.append(allocator, .{
                    .fixture = spec.name,
                    .category = spec.category,
                    .engine_key = "wasmtime_aot",
                    .engine_label = "wasmtime AOT",
                    .status = .unsupported,
                    .reason = reason,
                });
            } else {
                try target_list.append(allocator, try measureExecution(
                    allocator,
                    gpa,
                    io,
                    scratch.path,
                    &base_env,
                    spec,
                    "wasmtime_aot",
                    "wasmtime AOT",
                    &.{ wt, "run", "--allow-precompiled", wt_cwasm },
                    options.samples,
                    options.warmup,
                ));
            }
            try target_list.append(allocator, try measureExecution(
                allocator,
                gpa,
                io,
                scratch.path,
                &base_env,
                spec,
                "wasmtime_jit",
                "wasmtime JIT",
                &.{ wt, "run", wasm_path },
                options.samples,
                options.warmup,
            ));
        }

        // 5. Optional zwasm AOT & JIT
        if (zwasm_path) |zw| {
            if (zw_aot_unsupported) |reason| {
                try target_list.append(allocator, .{
                    .fixture = spec.name,
                    .category = spec.category,
                    .engine_key = "zwasm_aot",
                    .engine_label = "zwasm AOT",
                    .status = .unsupported,
                    .reason = reason,
                });
            } else {
                try target_list.append(allocator, try measureExecution(
                    allocator,
                    gpa,
                    io,
                    scratch.path,
                    &base_env,
                    spec,
                    "zwasm_aot",
                    "zwasm AOT",
                    &.{ zw, "run", zw_cwasm },
                    options.samples,
                    options.warmup,
                ));
            }
            try target_list.append(allocator, try measureExecution(
                allocator,
                gpa,
                io,
                scratch.path,
                &base_env,
                spec,
                "zwasm_jit",
                "zwasm JIT",
                &.{ zw, "run", "--engine", "jit", wasm_path },
                options.samples,
                options.warmup,
            ));
        }
    }

    var compile_geomeans: std.ArrayList(GeomeanEntry) = .empty;
    if (try buildCompileGeomeanEntry(allocator, compile_results.items, "wamrc_over_wamrc_o0", "wamrc / wamrc -O0", "wamrc", "wamrc_o0")) |gm| {
        try compile_geomeans.append(allocator, gm);
    }
    if (wasmtime_path != null) {
        if (try buildCompileGeomeanEntry(allocator, compile_results.items, "wamrc_over_wasmtime", "wamrc / wasmtime compile", "wamrc", "wasmtime")) |gm| {
            try compile_geomeans.append(allocator, gm);
        }
    }
    if (zwasm_path != null) {
        if (try buildCompileGeomeanEntry(allocator, compile_results.items, "wamrc_over_zwasm", "wamrc / zwasm compile", "wamrc", "zwasm")) |gm| {
            try compile_geomeans.append(allocator, gm);
        }
    }

    var compute_geomeans: std.ArrayList(GeomeanEntry) = .empty;
    if (try buildGeomeanEntry(allocator, compute_results.items, "wamr_jit_fast_over_aot", "wamr JIT .fast / wamr AOT (tracks #1144)", "wamr_jit_fast", "wamr_aot")) |gm| {
        try compute_geomeans.append(allocator, gm);
    }
    if (try buildGeomeanEntry(allocator, compute_results.items, "wamr_jit_full_over_aot", "wamr JIT .full / wamr AOT (tracks #1144)", "wamr_jit_full", "wamr_aot")) |gm| {
        try compute_geomeans.append(allocator, gm);
    }
    if (wasmtime_path != null) {
        if (try buildGeomeanEntry(allocator, compute_results.items, "wamr_aot_over_wasmtime_aot", "wamr AOT / wasmtime AOT (< 1.0x = wamr faster)", "wamr_aot", "wasmtime_aot")) |gm| {
            try compute_geomeans.append(allocator, gm);
        }
        if (try buildGeomeanEntry(allocator, compute_results.items, "wamr_jit_fast_over_wasmtime_jit", "wamr JIT .fast / wasmtime JIT (< 1.0x = wamr faster)", "wamr_jit_fast", "wasmtime_jit")) |gm| {
            try compute_geomeans.append(allocator, gm);
        }
    }
    if (zwasm_path != null) {
        if (try buildGeomeanEntry(allocator, compute_results.items, "zwasm_aot_over_wamr_aot", "zwasm AOT / wamr AOT (> 1.0x = wamr faster)", "zwasm_aot", "wamr_aot")) |gm| {
            try compute_geomeans.append(allocator, gm);
        }
        if (try buildGeomeanEntry(allocator, compute_results.items, "zwasm_jit_over_wamr_jit_fast", "zwasm JIT / wamr JIT .fast (> 1.0x = wamr faster)", "zwasm_jit", "wamr_jit_fast")) |gm| {
            try compute_geomeans.append(allocator, gm);
        }
    }

    const host = try collectHostInfo(allocator, io, &base_env);
    const report: Report = .{
        .host = host,
        .samples = options.samples,
        .warmup = options.warmup,
        .include_simd = options.include_simd,
        .skip_compile = options.skip_compile,
        .engines = engines.items,
        .fixtures = fixture_metas.items,
        .compile_results = compile_results.items,
        .coldstart_results = coldstart_results.items,
        .compute_results = compute_results.items,
        .compile_geomeans = compile_geomeans.items,
        .compute_geomeans = compute_geomeans.items,
    };

    const markdown = try renderMarkdown(allocator, &report);
    try std.Io.File.stdout().writeStreamingAll(io, markdown);

    if (options.out_path) |path| {
        if (std.fs.path.dirname(path)) |dir| try cwd.createDirPath(io, dir);
        try cwd.writeFile(io, .{ .sub_path = path, .data = markdown });
        std.debug.print("[bench-compute] wrote Markdown report to {s}\n", .{path});
    }
    if (options.json_path) |path| {
        const json_bytes = try renderJson(allocator, &report);
        if (std.fs.path.dirname(path)) |dir| try cwd.createDirPath(io, dir);
        try cwd.writeFile(io, .{ .sub_path = path, .data = json_bytes });
        std.debug.print("[bench-compute] wrote JSON report to {s}\n", .{path});
    }

    cleanup_pending = false;
    try scratch.destroy(io);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    var options = parseOptions(allocator, args[1..]) catch |err| {
        if (err == error.HelpRequested) {
            try std.Io.File.stdout().writeStreamingAll(init.io, usage);
            return;
        }
        std.debug.print("error: {s}\n{s}", .{ @errorName(err), usage });
        std.process.exit(2);
    };
    defer options.deinit(allocator);

    benchmark(init, options) catch |err| {
        std.debug.print("[bench-compute] error: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

// ── Unit tests ───────────────────────────────────────────────────────────────

test "parseOptions parses flags, filters, and rejects invalid arguments" {
    const allocator = std.testing.allocator;
    var opts = try parseOptions(allocator, &.{
        "--samples=7",
        "--warmup",
        "2",
        "--filter",
        "fib_rec,memmove",
        "--filter=sieve",
        "--include-simd",
        "--skip-compile",
        "--skip-build",
        "--wasmtime-path=/opt/wasmtime",
        "--zwasm-path",
        "/opt/zwasm",
        "--wamr-path",
        "/bin/wamr",
        "--wamrc-path=/bin/wamrc",
        "--fixtures-dir",
        "/tmp/fixtures",
        "--out",
        "report.md",
        "--json=report.json",
        "--repo-root",
        "/repo",
    });
    defer opts.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 7), opts.samples);
    try std.testing.expectEqual(@as(usize, 2), opts.warmup);
    try std.testing.expectEqual(@as(usize, 3), opts.filters.items.len);
    try std.testing.expectEqualStrings("fib_rec", opts.filters.items[0]);
    try std.testing.expectEqualStrings("memmove", opts.filters.items[1]);
    try std.testing.expectEqualStrings("sieve", opts.filters.items[2]);
    try std.testing.expect(opts.include_simd);
    try std.testing.expect(opts.skip_compile);
    try std.testing.expect(opts.skip_build);
    try std.testing.expectEqualStrings("/opt/wasmtime", opts.wasmtime_path.?);
    try std.testing.expectEqualStrings("/opt/zwasm", opts.zwasm_path.?);
    try std.testing.expectEqualStrings("/bin/wamr", opts.wamr_path.?);
    try std.testing.expectEqualStrings("/bin/wamrc", opts.wamrc_path.?);
    try std.testing.expectEqualStrings("/tmp/fixtures", opts.fixtures_dir.?);
    try std.testing.expectEqualStrings("report.md", opts.out_path.?);
    try std.testing.expectEqualStrings("report.json", opts.json_path.?);
    try std.testing.expectEqualStrings("/repo", opts.repo_root.?);

    try std.testing.expectError(error.HelpRequested, parseOptions(allocator, &.{"--help"}));
    try std.testing.expectError(error.EmptyMeasurements, parseOptions(allocator, &.{ "--samples", "0" }));
    try std.testing.expectError(error.UnknownOption, parseOptions(allocator, &.{"--bogus"}));
    try std.testing.expectError(error.MissingOptionValue, parseOptions(allocator, &.{"--out"}));
    try std.testing.expectError(error.EmptyFilter, parseOptions(allocator, &.{ "--filter", " , " }));
}

test "selectFixtures gates SIMD behind --include-simd and applies substring filters" {
    const allocator = std.testing.allocator;
    const default_set = try selectFixtures(allocator, &builtin_fixtures, false, &.{});
    defer allocator.free(default_set);
    for (default_set) |fix| try std.testing.expect(!fix.opt_in_simd);
    try std.testing.expectEqual(builtin_fixtures.len - 1, default_set.len);

    const simd_set = try selectFixtures(allocator, &builtin_fixtures, true, &.{});
    defer allocator.free(simd_set);
    try std.testing.expectEqual(builtin_fixtures.len, simd_set.len);

    const filtered = try selectFixtures(allocator, &builtin_fixtures, true, &.{ "memmove", "simd" });
    defer allocator.free(filtered);
    try std.testing.expectEqual(@as(usize, 2), filtered.len);
    try std.testing.expectEqualStrings("memmove", filtered[0].name);
    try std.testing.expectEqualStrings("simd_vec", filtered[1].name);

    const simd_without_flag = try selectFixtures(allocator, &builtin_fixtures, false, &.{"simd_vec"});
    defer allocator.free(simd_without_flag);
    try std.testing.expectEqual(@as(usize, 0), simd_without_flag.len);
}

test "summarizeDurations and computeGeomeanRatio compute accurate median, p95, RSS, and geomean" {
    const allocator = std.testing.allocator;
    const durations = [_]f64{ 12.0, 10.0, 14.0, 11.0, 20.0, 13.0 };
    const rss = [_]u64{ 4_000_000, 3_000_000, 5_000_000, 4_500_000 };
    const summary = try summarizeDurations(allocator, &durations, &rss);
    try std.testing.expectEqual(@as(usize, 6), summary.samples);
    try std.testing.expectApproxEqAbs(@as(f64, 12.5), summary.median_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 20.0), summary.p95_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), summary.min_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 20.0), summary.max_ms, 1e-9);
    try std.testing.expectEqual(@as(?u64, 4_250_000), summary.median_rss_bytes);
    try std.testing.expectEqual(@as(?u64, 5_000_000), summary.max_rss_bytes);

    const pairs = [_]RatioPair{
        .{ .numerator = 20.0, .denominator = 10.0 }, // 2.0x
        .{ .numerator = 80.0, .denominator = 10.0 }, // 8.0x
    };
    const gm = (try computeGeomeanRatio(allocator, &pairs)).?;
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), gm, 1e-12);
    try std.testing.expectEqual(@as(?f64, null), try computeGeomeanRatio(allocator, &.{}));
    try std.testing.expectError(error.InvalidMeasurement, computeGeomeanRatio(allocator, &.{.{ .numerator = 0.0, .denominator = 1.0 }}));

    // Verify buildGeomeanEntry only pairs fixtures where both engines succeeded.
    const rows = [_]RunResult{
        .{ .fixture = "a", .category = .compute, .engine_key = "e1", .engine_label = "E1", .status = .ok, .stats = .{ .samples = 1, .mean_ms = 20, .median_ms = 20, .p95_ms = 20, .min_ms = 20, .max_ms = 20 } },
        .{ .fixture = "a", .category = .compute, .engine_key = "e2", .engine_label = "E2", .status = .ok, .stats = .{ .samples = 1, .mean_ms = 10, .median_ms = 10, .p95_ms = 10, .min_ms = 10, .max_ms = 10 } },
        .{ .fixture = "b", .category = .simd, .engine_key = "e1", .engine_label = "E1", .status = .unsupported, .reason = "UnsupportedV128" },
        .{ .fixture = "b", .category = .simd, .engine_key = "e2", .engine_label = "E2", .status = .ok, .stats = .{ .samples = 1, .mean_ms = 5, .median_ms = 5, .p95_ms = 5, .min_ms = 5, .max_ms = 5 } },
    };
    const entry = (try buildGeomeanEntry(allocator, &rows, "e1_over_e2", "E1 / E2", "e1", "e2")).?;
    try std.testing.expectEqual(@as(usize, 1), entry.fixture_count);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), entry.ratio, 1e-12);
}

test "parseChecksum and verifyChecksum enforce deterministic fixture output" {
    const ok_out = "memmove checksum=0xda023177bd681334\n";
    const parsed = try verifyChecksum("memmove", "0xda023177bd681334", ok_out);
    try std.testing.expectEqualStrings("0xda023177bd681334", parsed);

    const noisy_out = "debug line\r\nfib_rec checksum=0x0000000000E3D1B0\r\n";
    _ = try verifyChecksum("fib_rec", "0x0000000000e3d1b0", noisy_out);

    try std.testing.expectError(error.ChecksumMismatch, verifyChecksum("memmove", "0x0000000000000000", ok_out));
    try std.testing.expectError(error.MissingChecksum, parseChecksum("sieve", ok_out));
    try std.testing.expectError(error.InvalidChecksumFormat, parseChecksum("sieve", "sieve checksum=0x1234\n"));
    try std.testing.expectEqualStrings("UnsupportedV128", extractFailureTag("Error compiling to x86-64: error.UnsupportedV128\n", ""));
    try std.testing.expectEqualStrings("UnboundVReg", extractFailureTag("Error compiling to AArch64: error.UnboundVReg\n", ""));
}

test "renderMarkdown and renderJson produce complete, valid reports" {
    const allocator = std.testing.allocator;
    const engines = [_]EngineMeta{
        .{ .key = "wamr_aot", .label = "wamr AOT", .binary_path = "/bin/wamr", .version = "wamr dev" },
        .{ .key = "wasmtime_aot", .label = "wasmtime AOT", .binary_path = "/bin/wasmtime", .version = "wasmtime 50.0.1" },
    };
    const fixtures = [_]FixtureMeta{
        .{ .name = "small_fib", .category = .coldstart, .wasm_bytes = 451, .expected_checksum = "0x0000000043a53f82" },
        .{ .name = "memmove", .category = .bulk_memory, .wasm_bytes = 1372, .expected_checksum = "0xda023177bd681334" },
        .{ .name = "simd_vec", .category = .simd, .wasm_bytes = 3759, .expected_checksum = "0x4f8056cb86feb657" },
    };
    const compile_rows = [_]CompileResult{
        .{
            .fixture = "memmove",
            .category = .bulk_memory,
            .wasm_bytes = 1372,
            .compiler_key = "wamrc",
            .compiler_label = "wamrc compile",
            .status = .ok,
            .artifact_bytes = 2517,
            .stats = .{ .samples = 3, .mean_ms = 5.2, .median_ms = 5.1, .p95_ms = 5.5, .min_ms = 5.0, .max_ms = 5.5, .median_rss_bytes = 8 * 1024 * 1024, .max_rss_bytes = 8 * 1024 * 1024 },
        },
        .{
            .fixture = "simd_vec",
            .category = .simd,
            .wasm_bytes = 3759,
            .compiler_key = "wamrc",
            .compiler_label = "wamrc compile",
            .status = .unsupported,
            .reason = "UnsupportedV128",
        },
    };
    const coldstart_rows = [_]RunResult{
        .{
            .fixture = "small_fib",
            .category = .coldstart,
            .engine_key = "wamr_aot",
            .engine_label = "wamr AOT",
            .status = .ok,
            .checksum = "0x0000000043a53f82",
            .stats = .{ .samples = 3, .mean_ms = 1.8, .median_ms = 1.75, .p95_ms = 1.9, .min_ms = 1.7, .max_ms = 1.9, .median_rss_bytes = 3 * 1024 * 1024, .max_rss_bytes = 3 * 1024 * 1024 },
        },
    };
    const compute_rows = [_]RunResult{
        .{
            .fixture = "memmove",
            .category = .bulk_memory,
            .engine_key = "wamr_aot",
            .engine_label = "wamr AOT",
            .status = .ok,
            .checksum = "0xda023177bd681334",
            .stats = .{ .samples = 3, .mean_ms = 240.0, .median_ms = 240.0, .p95_ms = 245.0, .min_ms = 235.0, .max_ms = 245.0, .median_rss_bytes = 4 * 1024 * 1024, .max_rss_bytes = 4 * 1024 * 1024 },
        },
        .{
            .fixture = "memmove",
            .category = .bulk_memory,
            .engine_key = "wasmtime_aot",
            .engine_label = "wasmtime AOT",
            .status = .ok,
            .checksum = "0xda023177bd681334",
            .stats = .{ .samples = 3, .mean_ms = 20.0, .median_ms = 20.0, .p95_ms = 21.0, .min_ms = 19.5, .max_ms = 21.0, .median_rss_bytes = 16 * 1024 * 1024, .max_rss_bytes = 16 * 1024 * 1024 },
        },
        .{
            .fixture = "simd_vec",
            .category = .simd,
            .engine_key = "wamr_aot",
            .engine_label = "wamr AOT",
            .status = .unsupported,
            .reason = "UnsupportedV128",
        },
        .{
            .fixture = "simd_vec",
            .category = .simd,
            .engine_key = "wasmtime_aot",
            .engine_label = "wasmtime AOT",
            .status = .ok,
            .checksum = "0x4f8056cb86feb657",
            .stats = .{ .samples = 3, .mean_ms = 15.0, .median_ms = 15.0, .p95_ms = 15.5, .min_ms = 14.8, .max_ms = 15.5, .median_rss_bytes = 16 * 1024 * 1024, .max_rss_bytes = 16 * 1024 * 1024 },
        },
    };
    const compute_geomeans = [_]GeomeanEntry{
        .{
            .key = "wamr_aot_over_wasmtime_aot",
            .label = "wamr AOT / wasmtime AOT",
            .numerator_engine = "wamr_aot",
            .denominator_engine = "wasmtime_aot",
            .fixture_count = 1,
            .ratio = 12.25,
        },
    };
    const report: Report = .{
        .host = .{ .date = "2026-12-20", .os = "macos", .arch = "arm64", .cpu_count = "10", .cpu_model = "Apple M-series" },
        .samples = 3,
        .warmup = 1,
        .include_simd = true,
        .skip_compile = false,
        .engines = &engines,
        .fixtures = &fixtures,
        .compile_results = &compile_rows,
        .coldstart_results = &coldstart_rows,
        .compute_results = &compute_rows,
        .compile_geomeans = &.{},
        .compute_geomeans = &compute_geomeans,
    };

    const md = try renderMarkdown(allocator, &report);
    defer allocator.free(md);
    try std.testing.expect(std.mem.indexOf(u8, md, "## Compile Latency & Artifact Size") != null);
    try std.testing.expect(std.mem.indexOf(u8, md, "## Cold-Start Wall Time & Peak RSS") != null);
    try std.testing.expect(std.mem.indexOf(u8, md, "## Steady-State Compute, Bulk-Memory, & SIMD") != null);
    try std.testing.expect(std.mem.indexOf(u8, md, "UnsupportedV128") != null);
    try std.testing.expect(std.mem.indexOf(u8, md, "12.25x") != null);
    try std.testing.expect(std.mem.indexOf(u8, md, "0xda023177bd681334") != null);

    const json_text = try renderJson(allocator, &report);
    defer allocator.free(json_text);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_text, .{});
    defer parsed.deinit();
    const root_obj = parsed.value.object;
    try std.testing.expectEqual(@as(i64, 1), root_obj.get("schema_version").?.integer);
    try std.testing.expectEqualStrings("wamr-compute-benchmark", root_obj.get("kind").?.string);
    try std.testing.expectEqual(@as(usize, 2), root_obj.get("compile").?.array.items.len);
    try std.testing.expectEqual(@as(usize, 1), root_obj.get("coldstart").?.array.items.len);
    try std.testing.expectEqual(@as(usize, 4), root_obj.get("compute").?.array.items.len);
    const gm_compute = root_obj.get("geomean_ratios").?.object.get("compute").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), gm_compute.len);
    const ratio_val = gm_compute[0].object.get("ratio").?;
    const ratio_f64: f64 = switch (ratio_val) {
        .float => |v| v,
        .integer => |v| @floatFromInt(v),
        else => return error.UnexpectedJsonType,
    };
    try std.testing.expectApproxEqAbs(@as(f64, 12.25), ratio_f64, 1e-9);
}
