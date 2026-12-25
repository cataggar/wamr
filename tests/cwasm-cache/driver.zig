//! End-to-end driver for `wamr run --cache[=DIR]` / `--cache-clear` (#1141).
//!
//! Runs the just-built `-Djit=true` `wamr` against a tiny WASI module and
//! checks, via the `WAMR_AOT_DEBUG=1` cache diagnostics on stderr, that:
//!   * the first run misses and stores an entry; the next run hits;
//!   * a different JIT tier (`WAMR_JIT_FULL_OPT=1`, x86_64) or `--fuel` misses;
//!   * a corrupt entry falls back to a fresh compile and is replaced;
//!   * an unusable cache directory never fails the run;
//!   * `--cache-clear` with no input clears only cache-owned files and exits;
//!   * `--cache-clear` before a run forces a recompile;
//!   * bare `--cache` uses `$XDG_CACHE_HOME/wamr/cwasm`;
//!   * a group/other-writable or symlinked cache directory is refused, and
//!     `--cache-clear` deletes nothing through it (final or intermediate
//!     symlink);
//!   * `wamr serve` parses the same flags (`--cache-clear` with no
//!     component clears and exits; `--cache=` is rejected).
//! On Windows the cache fails closed (ACLs are not verified), so the driver
//! only checks that `--cache` runs succeed without writing anything and that
//! `--cache-clear` fails.
//!
//! Components (`wamr run`/`wamr serve` on a component) need the AOT
//! trampoline pool, unavailable on Windows and macOS-aarch64, so per-core
//! component caching is covered by `src/tests/cwasm_cache_test.zig`.
//!
//! Usage: `cwasm-cache-driver <wamr_exe> <hello_stdout.wasm> <scratch_dir>`
//!
//! Exit 0 (silently) on success; non-zero with a message on stderr otherwise.

const std = @import("std");
const builtin = @import("builtin");

const usage = "usage: cwasm-cache-driver <wamr_exe> <hello_stdout.wasm> <scratch_dir>\n";
const expected_stdout = "hello from jit\n";

const Ctx = struct {
    io: std.Io,
    allocator: std.mem.Allocator,
    wamr_exe: []const u8,
    wasm: []const u8,
    env: std.process.Environ.Map,

    fn run(self: *Ctx, extra_env: []const [2][]const u8, args: []const []const u8) !std.process.RunResult {
        return self.runSub("run", extra_env, args);
    }

    fn runSub(self: *Ctx, sub: []const u8, extra_env: []const [2][]const u8, args: []const []const u8) !std.process.RunResult {
        var env = try self.env.clone(self.allocator);
        defer env.deinit();
        for (extra_env) |kv| try env.put(kv[0], kv[1]);
        var argv: std.ArrayList([]const u8) = .empty;
        defer argv.deinit(self.allocator);
        try argv.appendSlice(self.allocator, &.{ self.wamr_exe, sub });
        try argv.appendSlice(self.allocator, args);
        return std.process.run(self.allocator, self.io, .{
            .argv = argv.items,
            .environ_map = &env,
            .timeout = .{ .duration = .{ .raw = .fromSeconds(120), .clock = .awake } },
        });
    }

    /// Run `wamr run <args> <wasm>`; require a clean exit with the guest's
    /// stdout and `needle` (when non-empty) in stderr.
    fn expectRun(self: *Ctx, label: []const u8, extra_env: []const [2][]const u8, args: []const []const u8, needle: []const u8) !void {
        var full: std.ArrayList([]const u8) = .empty;
        defer full.deinit(self.allocator);
        try full.appendSlice(self.allocator, args);
        try full.append(self.allocator, self.wasm);
        const r = try self.run(extra_env, full.items);
        defer self.allocator.free(r.stdout);
        defer self.allocator.free(r.stderr);
        const ok = r.term == .exited and r.term.exited == 0 and
            std.mem.eql(u8, r.stdout, expected_stdout) and
            (needle.len == 0 or std.mem.indexOf(u8, r.stderr, needle) != null);
        if (!ok) {
            std.debug.print("driver: FAIL [{s}]: term={any}\n  expected stderr to contain: {s}\n  stdout: {s}\n  stderr: {s}\n", .{ label, r.term, needle, r.stdout, r.stderr });
            return error.TestFailed;
        }
    }

    /// Run `wamr <sub> <args>`; require exit `code`, no stdout, and `needle`
    /// in stderr.
    fn expectExit(self: *Ctx, label: []const u8, sub: []const u8, args: []const []const u8, code: u8, needle: []const u8) !void {
        const r = try self.runSub(sub, &.{}, args);
        defer self.allocator.free(r.stdout);
        defer self.allocator.free(r.stderr);
        const ok = r.term == .exited and r.term.exited == code and r.stdout.len == 0 and
            std.mem.indexOf(u8, r.stderr, needle) != null;
        if (!ok) {
            std.debug.print("driver: FAIL [{s}]: term={any} (expected exit {d})\n  expected stderr to contain: {s}\n  stdout: {s}\n  stderr: {s}\n", .{ label, r.term, code, needle, r.stdout, r.stderr });
            return error.TestFailed;
        }
    }
};

fn isEntryName(name: []const u8) bool {
    return name.len == 64 + ".cwasm".len and std.mem.endsWith(u8, name, ".cwasm");
}

fn countEntries(io: std.Io, dir_path: []const u8) !usize {
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return 0,
        else => return err,
    };
    defer dir.close(io);
    var n: usize = 0;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (isEntryName(entry.name)) n += 1;
    }
    return n;
}

fn expectEntries(io: std.Io, label: []const u8, dir_path: []const u8, want: usize) !void {
    const got = try countEntries(io, dir_path);
    if (got != want) {
        std.debug.print("driver: FAIL [{s}]: expected {d} cache entries in {s}, found {d}\n", .{ label, want, dir_path, got });
        return error.TestFailed;
    }
}

/// Overwrite every cache entry with garbage; returns how many were hit.
fn corruptEntries(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8) !usize {
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (isEntryName(entry.name)) try names.append(allocator, try allocator.dupe(u8, entry.name));
    }
    for (names.items) |name| try dir.writeFile(io, .{ .sub_path = name, .data = "not a cache entry" });
    return names.items.len;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    if (args.len < 4) {
        std.debug.print(usage, .{});
        std.process.exit(2);
    }
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, args[3]);
    const scratch = try cwd.realPathFileAlloc(io, args[3], allocator);
    const cache_dir = try std.fs.path.join(allocator, &.{ scratch, "cache" });
    const cache_flag = try std.fmt.allocPrint(allocator, "--cache={s}", .{cache_dir});
    // Start from a clean slate if the build system reuses the scratch dir.
    cwd.deleteTree(io, cache_dir) catch {};

    var ctx: Ctx = .{
        .io = io,
        .allocator = allocator,
        .wamr_exe = args[1],
        .wasm = args[2],
        .env = try init.environ_map.clone(allocator),
    };
    for ([_][]const u8{ "WAMR_JIT_FULL_OPT", "WAMR_JIT_TIER", "WAMR_JIT_TIER1_THRESHOLD", "XDG_CACHE_HOME", "LOCALAPPDATA" }) |k|
        _ = ctx.env.swapRemove(k);
    try ctx.env.put("WAMR_AOT_DEBUG", "1");

    if (builtin.os.tag == .windows) {
        try ctx.expectRun("windows fails closed", &.{}, &.{cache_flag}, "cwasm cache disabled");
        try ctx.expectRun("windows fails closed (repeat)", &.{}, &.{cache_flag}, "cwasm cache disabled");
        try expectEntries(io, "windows fails closed", cache_dir, 0);
        try ctx.expectExit("windows clear fails closed", "run", &.{ cache_flag, "--cache-clear" }, 1, "not supported on this platform");
        return;
    }

    try ctx.expectRun("cold run stores", &.{}, &.{cache_flag}, "cwasm cache miss");
    try expectEntries(io, "cold run stores", cache_dir, 1);
    try ctx.expectRun("warm run hits", &.{}, &.{cache_flag}, "cwasm cache hit");
    try expectEntries(io, "warm run hits", cache_dir, 1);
    try ctx.expectRun("no --cache leaves cache untouched", &.{}, &.{}, "");
    try expectEntries(io, "no --cache leaves cache untouched", cache_dir, 1);

    // Without a baseline tier the default is the same fully optimized code.
    const tiered = builtin.cpu.arch == .x86_64;
    const entries: usize = if (tiered) 3 else 2;
    try ctx.expectRun("full optimization has its own entry", &.{.{ "WAMR_JIT_FULL_OPT", "1" }}, &.{cache_flag}, if (tiered) "cwasm cache miss" else "cwasm cache hit");
    try ctx.expectRun("full optimization hits", &.{.{ "WAMR_JIT_FULL_OPT", "1" }}, &.{cache_flag}, "cwasm cache hit");
    try ctx.expectRun("fuel misses", &.{}, &.{ cache_flag, "--fuel=100000000" }, "cwasm cache miss");
    try ctx.expectRun("fuel hits", &.{}, &.{ cache_flag, "--fuel=100000000" }, "cwasm cache hit");
    try expectEntries(io, "option-sensitive keys", cache_dir, entries);

    if (try corruptEntries(io, allocator, cache_dir) != entries) return error.TestFailed;
    try ctx.expectRun("corrupt entry recompiles", &.{}, &.{cache_flag}, "cwasm cache miss");
    try ctx.expectRun("corrupt entry replaced", &.{}, &.{cache_flag}, "cwasm cache hit");

    const not_a_dir = try std.fs.path.join(allocator, &.{ scratch, "not-a-dir" });
    try cwd.writeFile(io, .{ .sub_path = not_a_dir, .data = "file" });
    const bad_flag = try std.fmt.allocPrint(allocator, "--cache={s}", .{not_a_dir});
    try ctx.expectRun("unusable cache dir still runs", &.{}, &.{bad_flag}, "failed");

    // Untrusted directories are refused: group/other-writable, or reached
    // through a symlink. The run still succeeds without caching.
    const shared = try std.fs.path.join(allocator, &.{ scratch, "shared" });
    cwd.deleteTree(io, shared) catch {};
    try cwd.createDirPath(io, shared);
    try cwd.setFilePermissions(io, shared, .fromMode(0o777), .{});
    const shared_flag = try std.fmt.allocPrint(allocator, "--cache={s}", .{shared});
    try ctx.expectRun("world-writable dir refused", &.{}, &.{shared_flag}, "InsecureCacheDir");
    try expectEntries(io, "world-writable dir refused", shared, 0);
    const link = try std.fs.path.join(allocator, &.{ scratch, "cache-link" });
    cwd.deleteFile(io, link) catch {};
    try cwd.symLink(io, cache_dir, link, .{ .is_directory = true });
    const link_flag = try std.fmt.allocPrint(allocator, "--cache={s}", .{link});
    try ctx.expectRun("symlinked dir refused", &.{}, &.{link_flag}, "InsecureCacheDir");
    try expectEntries(io, "symlinked dir refused", cache_dir, entries);

    // `--cache-clear` applies the same checks: nothing is deleted through a
    // final or intermediate symlink, or in a shared directory.
    try ctx.expectExit("clear refuses symlinked dir", "run", &.{ link_flag, "--cache-clear" }, 1, "refusing to clear");
    const scratch_link = try std.fs.path.join(allocator, &.{ scratch, "scratch-link" });
    cwd.deleteFile(io, scratch_link) catch {};
    try cwd.symLink(io, scratch, scratch_link, .{ .is_directory = true });
    const via_parent = try std.fs.path.join(allocator, &.{ scratch_link, "cache" });
    const via_parent_flag = try std.fmt.allocPrint(allocator, "--cache={s}", .{via_parent});
    try ctx.expectExit("clear refuses intermediate symlink", "run", &.{ via_parent_flag, "--cache-clear" }, 1, "refusing to clear");
    try expectEntries(io, "clear refuses symlinks", cache_dir, entries);
    const planted = try std.fs.path.join(allocator, &.{ shared, "0000000000000000000000000000000000000000000000000000000000000000.cwasm" });
    try cwd.writeFile(io, .{ .sub_path = planted, .data = "not yours" });
    try ctx.expectExit("clear refuses shared dir", "run", &.{ shared_flag, "--cache-clear" }, 1, "refusing to clear");
    try expectEntries(io, "clear refuses shared dir", shared, 1);

    // Clear-only invocation: removes entries, keeps unrelated files.
    const keep = try std.fs.path.join(allocator, &.{ cache_dir, "keep.txt" });
    try cwd.writeFile(io, .{ .sub_path = keep, .data = "user data" });
    {
        const r = try ctx.run(&.{}, &.{ cache_flag, "--cache-clear" });
        const removed = try std.fmt.allocPrint(allocator, "removed {d} cached .cwasm file(s)", .{entries});
        const ok = r.term == .exited and r.term.exited == 0 and r.stdout.len == 0 and
            std.mem.indexOf(u8, r.stderr, removed) != null;
        if (!ok) {
            std.debug.print("driver: FAIL [clear-only]: term={any}\n  stdout: {s}\n  stderr: {s}\n", .{ r.term, r.stdout, r.stderr });
            return error.TestFailed;
        }
    }
    try expectEntries(io, "clear-only", cache_dir, 0);
    _ = try cwd.statFile(io, keep, .{});

    // `wamr serve` shares the flags; a component cannot be served here, but
    // clear-only and argument validation need none.
    try ctx.expectRun("repopulate", &.{}, &.{cache_flag}, "cwasm cache miss");
    try ctx.expectExit("serve clear-only", "serve", &.{ cache_flag, "--cache-clear" }, 0, "removed 1 cached .cwasm file(s)");
    try expectEntries(io, "serve clear-only", cache_dir, 0);
    try ctx.expectExit("serve rejects --cache=", "serve", &.{ "--cache=", "component.wasm" }, 2, "--cache= requires a directory path");
    try ctx.expectExit("serve --cache needs a component", "serve", &.{cache_flag}, 2, "missing component file");

    try ctx.expectRun("repopulate after serve clear", &.{}, &.{cache_flag}, "cwasm cache miss");
    try ctx.expectRun("clear then run recompiles", &.{}, &.{ "--cache-clear", cache_flag }, "cwasm cache miss");
    try expectEntries(io, "clear then run recompiles", cache_dir, 1);

    // Bare `--cache` resolves the platform default under the scratch dir.
    const default_base = try std.fs.path.join(allocator, &.{ scratch, "default-base" });
    const default_cache = try std.fs.path.join(allocator, &.{ default_base, "wamr", "cwasm" });
    cwd.deleteTree(io, default_base) catch {};
    const base_var = if (builtin.os.tag == .windows) "LOCALAPPDATA" else "XDG_CACHE_HOME";
    try ctx.expectRun("default dir stores", &.{.{ base_var, default_base }}, &.{"--cache"}, "cwasm cache miss");
    try ctx.expectRun("default dir hits", &.{.{ base_var, default_base }}, &.{"--cache"}, "cwasm cache hit");
    try expectEntries(io, "default dir", default_cache, 1);
}
