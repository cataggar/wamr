//! #1141 content-keyed `.cwasm` compilation cache: key derivation, entry
//! integrity, atomic publish, `clear`, and the cache-aware core/component
//! compile entry points.

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");

const cwasm_cache = wamr.cwasm_cache;
const component_aot_compile = wamr.component_aot_compile;
const aot_loader = wamr.aot_loader;
const aot_runtime = wamr.aot_runtime;
const core_types = wamr.types;
const testing = std.testing;

const can_exec_aot = switch (builtin.cpu.arch) {
    .x86_64, .aarch64 => true,
    else => false,
};

/// `(func (export "add42") (param i32) (result i32) local.get 0 i32.const 42 i32.add)` plus a memory.
const core_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x03, 0x02, 0x01, 0x00, 0x05, 0x03, 0x01, 0x00,
    0x01, 0x07, 0x12, 0x02, 0x06, 'm',  'e',  'm',
    'o',  'r',  'y',  0x02, 0x00, 0x05, 'a',  'd',
    'd',  '4',  '2',  0x00, 0x00, 0x0a, 0x09, 0x01,
    0x07, 0x00, 0x20, 0x00, 0x41, 0x2a, 0x6a, 0x0b,
};

const test_identity = "cwasm-cache-test-identity";

fn testKey(wasm: []const u8, opts: cwasm_cache.PrecompileOptions) ?cwasm_cache.Key {
    return cwasm_cache.cacheKey(cwasm_cache.compiler_build_id, test_identity, wasm, opts);
}

fn effectiveUid() u32 {
    if (comptime builtin.os.tag == .linux) return std.os.linux.geteuid();
    return std.c.geteuid();
}

/// Fake but structurally valid payload (AOT magic + version prefix).
fn fakeCwasm(comptime body: []const u8) [8 + body.len]u8 {
    var out: [8 + body.len]u8 = undefined;
    std.mem.writeInt(u32, out[0..4], wamr.emit_aot.aot_magic, .little);
    std.mem.writeInt(u32, out[4..8], wamr.emit_aot.aot_version, .little);
    @memcpy(out[8..], body);
    return out;
}

/// `chmod`, compiled only where the cache is `supported` (POSIX modes).
fn setMode(path: []const u8, mode: u32) !void {
    if (comptime !cwasm_cache.supported) return error.SkipZigTest;
    try std.Io.Dir.cwd().setFilePermissions(testing.io, path, std.Io.File.Permissions.fromMode(@intCast(mode)), .{});
}

const TmpCache = struct {
    tmp: testing.TmpDir,
    path: []u8,

    /// Skips on targets where the cache fails closed (see
    /// "cwasm_cache: unsupported platforms fail closed").
    fn init() !TmpCache {
        if (comptime !cwasm_cache.supported) return error.SkipZigTest;
        var tmp = testing.tmpDir(.{ .iterate = true });
        errdefer tmp.cleanup();
        const path = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}/cache", .{tmp.sub_path});
        return .{ .tmp = tmp, .path = path };
    }

    fn cache(self: *const TmpCache) cwasm_cache.Cache {
        return .{ .io = testing.io, .dir_path = self.path, .identity = test_identity };
    }

    /// `.zig-cache/tmp/<sub>/<name>`, owned by the testing allocator.
    fn sibling(self: *const TmpCache, name: []const u8) ![]u8 {
        return std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}/{s}", .{ self.tmp.sub_path, name });
    }

    /// Create the cache directory as the cache itself would (mode 0700),
    /// independent of the process umask.
    fn makeTrustedDir(self: *const TmpCache) !void {
        try std.Io.Dir.cwd().createDirPath(testing.io, self.path);
        try setMode(self.path, 0o700);
    }

    fn entryCount(self: *const TmpCache) !usize {
        var dir = std.Io.Dir.cwd().openDir(testing.io, self.path, .{ .iterate = true }) catch |err| switch (err) {
            error.FileNotFound => return 0,
            else => return err,
        };
        defer dir.close(testing.io);
        var n: usize = 0;
        var it = dir.iterate();
        while (try it.next(testing.io)) |entry| {
            if (cwasm_cache.isCacheFileName(entry.name)) n += 1;
        }
        return n;
    }

    fn entryPath(self: *const TmpCache, key: cwasm_cache.Key) ![]u8 {
        var buf: [70]u8 = undefined;
        return std.fs.path.join(testing.allocator, &.{ self.path, cwasm_cache.entryName(key, &buf) });
    }

    fn deinit(self: *TmpCache) void {
        testing.allocator.free(self.path);
        self.tmp.cleanup();
    }
};

test "cwasm_cache: key is stable and sensitive to identity, input, and codegen options" {
    const base: cwasm_cache.PrecompileOptions = .{ .pass_preset = .fast, .jit_tier = .ssa };
    const k = testKey(&core_wasm, base).?;
    try testing.expectEqual(k, testKey(&core_wasm, base).?);

    var changed_input = core_wasm;
    changed_input[changed_input.len - 3] = 0x2b; // i32.const 43
    var full = base;
    full.pass_preset = .full;
    var no_opt = base;
    no_opt.optimize = false;
    var tiered = base;
    tiered.jit_tier = .tiered;
    var fuel = base;
    fuel.fuel_points = true;
    var cancel = base;
    cancel.cancel_points = true;
    var verify = base;
    verify.verify_mode = if (base.verify_mode == .off) .after_each_pass else .off;
    var other_arch = base;
    other_arch.target_arch = if (base.target_arch == .x86_64) .aarch64 else .x86_64;
    var tail_dup = base;
    tail_dup.tail_duplication.max_blocks += 1;

    const variants = [_]?cwasm_cache.Key{
        cwasm_cache.cacheKey(cwasm_cache.compiler_build_id, "other-caller-identity", &core_wasm, base),
        cwasm_cache.cacheKey("src=other-wamr-build;options=", test_identity, &core_wasm, base),
        testKey(&changed_input, base),
        testKey(&core_wasm, full),
        testKey(&core_wasm, no_opt),
        testKey(&core_wasm, tiered),
        testKey(&core_wasm, fuel),
        testKey(&core_wasm, cancel),
        testKey(&core_wasm, verify),
        testKey(&core_wasm, other_arch),
        testKey(&core_wasm, tail_dup),
    };
    for (variants, 0..) |v, i| {
        try testing.expect(!std.mem.eql(u8, &k, &v.?));
        for (variants[i + 1 ..]) |w| try testing.expect(!std.mem.eql(u8, &v.?, &w.?));
    }

    // Diagnostic-only module index and the instantiate-time tier-1
    // threshold do not affect emitted code, so identical cores share entries.
    var same = base;
    same.module_idx = 7;
    same.tier1_threshold = 1;
    try testing.expectEqual(k, testKey(&core_wasm, same).?);
}

test "cwasm_cache: options that cannot be replayed from an artifact bypass the cache" {
    var metrics: wamr.component_aot_compile.PrecompileOptions = .{};
    var m: @TypeOf(metrics.metrics.?.*) = .{};
    metrics.metrics = &m;
    var lazy: cwasm_cache.PrecompileOptions = .{};
    lazy.lazy_jit = true;
    var timing: cwasm_cache.PrecompileOptions = .{};
    timing.pass_timing.enabled = true;
    var frames: cwasm_cache.PrecompileOptions = .{};
    frames.frame_attribution.enabled = true;
    var tail_log: cwasm_cache.PrecompileOptions = .{};
    tail_log.tail_duplication.log = true;
    var lazy_skip: cwasm_cache.PrecompileOptions = .{};
    lazy_skip.baseline_lazy_skip = &.{true};
    for ([_]cwasm_cache.PrecompileOptions{ metrics, lazy, timing, frames, tail_log, lazy_skip }) |opts| {
        try testing.expect(!cwasm_cache.isCacheable(opts));
        try testing.expect(testKey(&core_wasm, opts) == null);
    }

    const saved = wamr.aot_bisect.global;
    defer wamr.aot_bisect.global = saved;
    wamr.aot_bisect.global = .{ .limit = .{ .n = 1 } };
    try testing.expect(testKey(&core_wasm, .{}) == null);
    wamr.aot_bisect.global = saved;
    try testing.expect(testKey(&core_wasm, .{}) != null);

    // A bypassed compile still succeeds and never touches the cache.
    var tc = try TmpCache.init();
    defer tc.deinit();
    const c = tc.cache();
    const compiled = try cwasm_cache.compileCoreWasm(testing.allocator, &c, &core_wasm, metrics);
    defer testing.allocator.free(compiled.cwasm);
    try testing.expectEqual(cwasm_cache.Outcome.bypassed, compiled.outcome);
    try testing.expectEqual(@as(usize, 0), try tc.entryCount());
}

test "cwasm_cache: store publishes atomically and lookup round-trips by key" {
    var tc = try TmpCache.init();
    defer tc.deinit();
    const c = tc.cache();
    const key = testKey(&core_wasm, .{}).?;
    var other_key = key;
    other_key[0] ^= 0xff;

    try testing.expect(c.lookup(testing.allocator, key) == null); // directory absent
    const payload = fakeCwasm("first");
    try c.store(key, &payload);
    try testing.expectEqual(@as(usize, 1), try tc.entryCount());

    const got = c.lookup(testing.allocator, key) orelse return error.TestExpectedHit;
    defer testing.allocator.free(got);
    try testing.expectEqualSlices(u8, &payload, got);
    try testing.expect(c.lookup(testing.allocator, other_key) == null);

    // Overwrite in place; no temp files are left behind.
    const replacement = fakeCwasm("second-longer-payload");
    try c.store(key, &replacement);
    try testing.expectEqual(@as(usize, 1), try tc.entryCount());
    const got2 = c.lookup(testing.allocator, key) orelse return error.TestExpectedHit;
    defer testing.allocator.free(got2);
    try testing.expectEqualSlices(u8, &replacement, got2);

    if (@hasDecl(std.Io.File.Permissions, "fromMode")) {
        const entry = try tc.entryPath(key);
        defer testing.allocator.free(entry);
        const st = try std.Io.Dir.cwd().statFile(testing.io, entry, .{});
        try testing.expectEqual(@as(std.posix.mode_t, 0o600), st.permissions.toMode() & 0o777);
        const dst = try std.Io.Dir.cwd().statFile(testing.io, tc.path, .{});
        try testing.expectEqual(@as(std.posix.mode_t, 0o700), dst.permissions.toMode() & 0o777);
    }
}

test "cwasm_cache: corrupt, truncated, misnamed, and non-cwasm entries degrade to a miss" {
    var tc = try TmpCache.init();
    defer tc.deinit();
    const c = tc.cache();
    const key = testKey(&core_wasm, .{}).?;
    const payload = fakeCwasm("payload-bytes");
    const entry = try tc.entryPath(key);
    defer testing.allocator.free(entry);
    const cwd = std.Io.Dir.cwd();

    try c.store(key, &payload);
    const good = try cwd.readFileAlloc(testing.io, entry, testing.allocator, .unlimited);
    defer testing.allocator.free(good);

    // Flipped payload byte (digest mismatch).
    var flipped = try testing.allocator.dupe(u8, good);
    defer testing.allocator.free(flipped);
    flipped[flipped.len - 1] ^= 0x01;
    try cwd.writeFile(testing.io, .{ .sub_path = entry, .data = flipped });
    try testing.expect(c.lookup(testing.allocator, key) == null);

    // Truncated payload and truncated header.
    try cwd.writeFile(testing.io, .{ .sub_path = entry, .data = good[0 .. good.len - 3] });
    try testing.expect(c.lookup(testing.allocator, key) == null);
    try cwd.writeFile(testing.io, .{ .sub_path = entry, .data = good[0..10] });
    try testing.expect(c.lookup(testing.allocator, key) == null);
    try cwd.writeFile(testing.io, .{ .sub_path = entry, .data = "" });
    try testing.expect(c.lookup(testing.allocator, key) == null);

    // Bad magic.
    var bad_magic = try testing.allocator.dupe(u8, good);
    defer testing.allocator.free(bad_magic);
    bad_magic[0] ^= 0xff;
    try cwd.writeFile(testing.io, .{ .sub_path = entry, .data = bad_magic });
    try testing.expect(c.lookup(testing.allocator, key) == null);

    // A valid entry for another key copied under this key's name.
    var other_key = key;
    other_key[31] ^= 0x01;
    try c.store(other_key, &payload);
    const other_entry = try tc.entryPath(other_key);
    defer testing.allocator.free(other_entry);
    const other_bytes = try cwd.readFileAlloc(testing.io, other_entry, testing.allocator, .unlimited);
    defer testing.allocator.free(other_bytes);
    try cwd.writeFile(testing.io, .{ .sub_path = entry, .data = other_bytes });
    try testing.expect(c.lookup(testing.allocator, key) == null);

    // Payload with a valid digest that is not a `.cwasm` image.
    try c.store(key, "not a cwasm");
    try testing.expect(c.lookup(testing.allocator, key) == null);

    // A directory where the entry should be.
    try cwd.deleteFile(testing.io, entry);
    try cwd.createDirPath(testing.io, entry);
    try testing.expect(c.lookup(testing.allocator, key) == null);
}

test "cwasm_cache: clear removes only cache-owned files" {
    var tc = try TmpCache.init();
    defer tc.deinit();
    const c = tc.cache();
    try testing.expectEqual(cwasm_cache.ClearResult{}, try cwasm_cache.clear(testing.io, tc.path));

    const key = testKey(&core_wasm, .{}).?;
    var key2 = key;
    key2[5] ^= 0x10;
    const payload = fakeCwasm("x");
    try c.store(key, &payload);
    try c.store(key2, &payload);

    var dir = try std.Io.Dir.cwd().openDir(testing.io, tc.path, .{});
    defer dir.close(testing.io);
    var name_buf: [70]u8 = undefined;
    const stale_temp = try std.fmt.allocPrint(testing.allocator, "{s}.tmp-0123456789abcdef", .{cwasm_cache.entryName(key, &name_buf)});
    defer testing.allocator.free(stale_temp);
    try dir.writeFile(testing.io, .{ .sub_path = stale_temp, .data = "partial" });
    const keep = [_][]const u8{ "keep.txt", "ABCDEF.cwasm", "0123.cwasm", "notes.cwasm.tmp-1" };
    for (keep) |name| try dir.writeFile(testing.io, .{ .sub_path = name, .data = "user data" });
    try dir.createDirPath(testing.io, "subdir");

    const result = try cwasm_cache.clear(testing.io, tc.path);
    try testing.expectEqual(@as(usize, 3), result.removed);
    try testing.expectEqual(@as(usize, 0), result.failed);
    try testing.expectEqual(@as(usize, 0), try tc.entryCount());
    for (keep) |name| _ = try dir.statFile(testing.io, name, .{});
    _ = try dir.statFile(testing.io, "subdir", .{});
}

test "cwasm_cache: compileCoreWasm misses, stores, then serves identical executable bytes" {
    var tc = try TmpCache.init();
    defer tc.deinit();
    const c = tc.cache();
    const opts: cwasm_cache.PrecompileOptions = .{ .pass_preset = .full };

    const disabled = try cwasm_cache.compileCoreWasm(testing.allocator, null, &core_wasm, opts);
    defer testing.allocator.free(disabled.cwasm);
    try testing.expectEqual(cwasm_cache.Outcome.disabled, disabled.outcome);

    const first = try cwasm_cache.compileCoreWasm(testing.allocator, &c, &core_wasm, opts);
    defer testing.allocator.free(first.cwasm);
    try testing.expectEqual(cwasm_cache.Outcome.stored, first.outcome);
    try testing.expectEqualSlices(u8, disabled.cwasm, first.cwasm);

    const second = try cwasm_cache.compileCoreWasm(testing.allocator, &c, &core_wasm, opts);
    defer testing.allocator.free(second.cwasm);
    try testing.expectEqual(cwasm_cache.Outcome.hit, second.outcome);
    try testing.expectEqualSlices(u8, first.cwasm, second.cwasm);

    // A preset change is a different key: miss + new entry.
    var fast = opts;
    fast.pass_preset = .fast;
    const third = try cwasm_cache.compileCoreWasm(testing.allocator, &c, &core_wasm, fast);
    defer testing.allocator.free(third.cwasm);
    try testing.expectEqual(cwasm_cache.Outcome.stored, third.outcome);
    try testing.expectEqual(@as(usize, 2), try tc.entryCount());

    if (comptime !can_exec_aot) return;
    var module = try aot_loader.load(second.cwasm, testing.allocator);
    defer aot_loader.unload(&module, testing.allocator);
    const inst = try aot_runtime.instantiate(&module, testing.allocator);
    defer aot_runtime.destroy(inst);
    try aot_runtime.mapCodeExecutable(inst);
    const fn_idx = aot_runtime.findExportFunc(inst, "add42") orelse return error.TestFailed;
    var results_buf: [1]aot_runtime.ScalarResult = .{.{ .i32 = 0 }};
    const results = try aot_runtime.callFuncScalar(inst, fn_idx, &.{.i32}, &.{.i32}, &.{.{ .i32 = 100 }}, &results_buf);
    try testing.expectEqual(@as(i32, 142), results[0].i32);
}

test "cwasm_cache: a corrupt entry is recompiled and replaced; an unwritable cache never fails the compile" {
    var tc = try TmpCache.init();
    defer tc.deinit();
    const c = tc.cache();
    const opts: cwasm_cache.PrecompileOptions = .{};
    const first = try cwasm_cache.compileCoreWasm(testing.allocator, &c, &core_wasm, opts);
    defer testing.allocator.free(first.cwasm);
    try testing.expectEqual(cwasm_cache.Outcome.stored, first.outcome);

    const entry = try tc.entryPath(testKey(&core_wasm, opts).?);
    defer testing.allocator.free(entry);
    try std.Io.Dir.cwd().writeFile(testing.io, .{ .sub_path = entry, .data = "garbage" });
    const repaired = try cwasm_cache.compileCoreWasm(testing.allocator, &c, &core_wasm, opts);
    defer testing.allocator.free(repaired.cwasm);
    try testing.expectEqual(cwasm_cache.Outcome.stored, repaired.outcome);
    try testing.expectEqualSlices(u8, first.cwasm, repaired.cwasm);
    const hit = try cwasm_cache.compileCoreWasm(testing.allocator, &c, &core_wasm, opts);
    defer testing.allocator.free(hit.cwasm);
    try testing.expectEqual(cwasm_cache.Outcome.hit, hit.outcome);

    // Cache "directory" is a regular file: store fails, compile succeeds.
    const file_path = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}/not-a-dir", .{tc.tmp.sub_path});
    defer testing.allocator.free(file_path);
    try std.Io.Dir.cwd().writeFile(testing.io, .{ .sub_path = file_path, .data = "file" });
    const broken: cwasm_cache.Cache = .{ .io = testing.io, .dir_path = file_path, .identity = test_identity };
    const failed = try cwasm_cache.compileCoreWasm(testing.allocator, &broken, &core_wasm, opts);
    defer testing.allocator.free(failed.cwasm);
    try testing.expectEqual(cwasm_cache.Outcome.store_failed, failed.outcome);
    try testing.expect(failed.store_error != null);
    try testing.expectEqualSlices(u8, first.cwasm, failed.cwasm);
}

/// LEB128-encode `v`.
fn writeLeb(out: *std.ArrayList(u8), v: u32) !void {
    var x = v;
    while (true) {
        var b: u8 = @intCast(x & 0x7f);
        x >>= 7;
        if (x != 0) b |= 0x80;
        try out.append(testing.allocator, b);
        if (x == 0) break;
    }
}

/// Component with two byte-identical core modules (no instances needed:
/// the in-memory precompile only walks `core_modules`).
fn buildTwoCoreComponent() ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(testing.allocator);
    try out.appendSlice(testing.allocator, &.{ 0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00 });
    for (0..2) |_| {
        try out.append(testing.allocator, 1); // core module section
        try writeLeb(&out, @intCast(core_wasm.len));
        try out.appendSlice(testing.allocator, &core_wasm);
    }
    return out.toOwnedSlice(testing.allocator);
}

test "cwasm_cache: component cores are cached per core content" {
    const component_bytes = try buildTwoCoreComponent();
    defer testing.allocator.free(component_bytes);
    var tc = try TmpCache.init();
    defer tc.deinit();
    const c = tc.cache();
    const opts: cwasm_cache.PrecompileOptions = .{ .jit_tier = .ssa, .pass_preset = .fast };

    var first = try component_aot_compile.precompileComponentInMemoryCached(testing.allocator, component_bytes, opts, &c);
    defer first.deinit();
    try testing.expectEqual(@as(usize, 2), first.precompiledCores().len);
    // The second, byte-identical core hits the entry the first just stored.
    try testing.expectEqual(cwasm_cache.Stats{ .stored = 1, .hits = 1 }, first.cache_stats);
    try testing.expectEqual(@as(usize, 1), try tc.entryCount());

    var second = try component_aot_compile.precompileComponentInMemoryCached(testing.allocator, component_bytes, opts, &c);
    defer second.deinit();
    try testing.expectEqual(cwasm_cache.Stats{ .hits = 2 }, second.cache_stats);
    for (first.precompiledCores(), second.precompiledCores()) |a, b|
        try testing.expectEqualSlices(u8, a.cwasm_bytes, b.cwasm_bytes);

    var uncached = try component_aot_compile.precompileComponentInMemory(testing.allocator, component_bytes, opts);
    defer uncached.deinit();
    try testing.expectEqual(cwasm_cache.Stats{}, uncached.cache_stats);
    try testing.expectEqualSlices(u8, uncached.precompiledCores()[0].cwasm_bytes, second.precompiledCores()[0].cwasm_bytes);
}

test "cwasm_cache: defaultDir honours XDG_CACHE_HOME, HOME, and the platform layout" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    var env = std.process.Environ.Map.init(testing.allocator);
    defer env.deinit();
    try testing.expectError(error.NoCacheDir, cwasm_cache.defaultDir(testing.allocator, &env));

    try env.put("HOME", "/home/u");
    const home_dir = try cwasm_cache.defaultDir(testing.allocator, &env);
    defer testing.allocator.free(home_dir);
    const expected_home = if (comptime builtin.os.tag.isDarwin()) "/home/u/Library/Caches/wamr/cwasm" else "/home/u/.cache/wamr/cwasm";
    try testing.expectEqualStrings(expected_home, home_dir);

    try env.put("XDG_CACHE_HOME", "relative/ignored");
    const relative = try cwasm_cache.defaultDir(testing.allocator, &env);
    defer testing.allocator.free(relative);
    try testing.expectEqualStrings(expected_home, relative);

    try env.put("XDG_CACHE_HOME", "/xdg");
    const xdg = try cwasm_cache.defaultDir(testing.allocator, &env);
    defer testing.allocator.free(xdg);
    try testing.expectEqualStrings("/xdg/wamr/cwasm", xdg);
}

test "cwasm_cache: hostIdentity fingerprints the running executable" {
    var buf: [cwasm_cache.identity_buf_len]u8 = undefined;
    const id = cwasm_cache.hostIdentity(testing.io, &buf) orelse return error.SkipZigTest;
    try testing.expect(std.mem.indexOf(u8, id, wamr.version.string) != null);
    try testing.expect(std.mem.indexOf(u8, id, "mtime=") != null);
    var buf2: [cwasm_cache.identity_buf_len]u8 = undefined;
    try testing.expectEqualStrings(id, cwasm_cache.hostIdentity(testing.io, &buf2).?);
}

test "cwasm_cache: a different compiler build identity misses" {
    // build.zig bakes a digest of the wamr sources plus every build option
    // into the compiler; an upgraded wamr library under an unchanged host
    // executable therefore keys differently.
    try testing.expect(std.mem.startsWith(u8, cwasm_cache.compiler_build_id, "src="));
    try testing.expect(std.mem.indexOf(u8, cwasm_cache.compiler_build_id, "jit=") != null);
    const upgraded = "src=upgraded-wamr-library;options=";
    const k = testKey(&core_wasm, .{}).?;
    try testing.expect(!std.mem.eql(u8, &k, &cwasm_cache.cacheKey(upgraded, test_identity, &core_wasm, .{}).?));
    try testing.expect(cwasm_cache.cacheKey("", test_identity, &core_wasm, .{}) == null);

    var tc = try TmpCache.init();
    defer tc.deinit();
    const c = tc.cache();
    const first = try cwasm_cache.compileCoreWasm(testing.allocator, &c, &core_wasm, .{});
    defer testing.allocator.free(first.cwasm);
    try testing.expectEqual(cwasm_cache.Outcome.stored, first.outcome);

    var newer = tc.cache();
    newer.compiler_id = upgraded;
    const after_upgrade = try cwasm_cache.compileCoreWasm(testing.allocator, &newer, &core_wasm, .{});
    defer testing.allocator.free(after_upgrade.cwasm);
    try testing.expectEqual(cwasm_cache.Outcome.stored, after_upgrade.outcome);
    try testing.expectEqual(@as(usize, 2), try tc.entryCount());

    var unknown = tc.cache();
    unknown.compiler_id = "";
    const unidentified = try cwasm_cache.compileCoreWasm(testing.allocator, &unknown, &core_wasm, .{});
    defer testing.allocator.free(unidentified.cwasm);
    try testing.expectEqual(cwasm_cache.Outcome.bypassed, unidentified.outcome);
}

test "cwasm_cache: symlinked cache directories and path components are rejected" {
    var tc = try TmpCache.init();
    defer tc.deinit();
    const c = tc.cache();
    const key = testKey(&core_wasm, .{}).?;
    const payload = fakeCwasm("victim");
    try c.store(key, &payload);
    const real_hit = c.lookup(testing.allocator, key) orelse return error.TestExpectedHit;
    testing.allocator.free(real_hit);

    // `<tmp>/link -> cache`: the same directory, reached through a symlink.
    try tc.tmp.dir.symLink(testing.io, "cache", "link", .{ .is_directory = true });
    const link_path = try tc.sibling("link");
    defer testing.allocator.free(link_path);
    const via_link: cwasm_cache.Cache = .{ .io = testing.io, .dir_path = link_path, .identity = test_identity };
    try testing.expect(via_link.lookup(testing.allocator, key) == null);
    try testing.expectError(error.InsecureCacheDir, via_link.store(key, &payload));

    // A symlink in an intermediate component: `<tmp>/link/sub`.
    const sub_path = try std.fs.path.join(testing.allocator, &.{ tc.path, "sub" });
    defer testing.allocator.free(sub_path);
    const sub: cwasm_cache.Cache = .{ .io = testing.io, .dir_path = sub_path, .identity = test_identity };
    try sub.store(key, &payload);
    const linked_sub_path = try std.fs.path.join(testing.allocator, &.{ link_path, "sub" });
    defer testing.allocator.free(linked_sub_path);
    const via_component: cwasm_cache.Cache = .{ .io = testing.io, .dir_path = linked_sub_path, .identity = test_identity };
    try testing.expect(via_component.lookup(testing.allocator, key) == null);
    try testing.expectError(error.InsecureCacheDir, via_component.store(key, &payload));
    try testing.expectError(error.InsecureCacheDir, cwasm_cache.openTrustedDir(testing.io, linked_sub_path, .{}));

    // `clear` refuses both spellings and deletes nothing behind them.
    try testing.expectError(error.InsecureCacheDir, cwasm_cache.clear(testing.io, link_path));
    try testing.expectError(error.InsecureCacheDir, cwasm_cache.clear(testing.io, linked_sub_path));
    const kept = c.lookup(testing.allocator, key) orelse return error.TestExpectedHit;
    testing.allocator.free(kept);
    const kept_sub = sub.lookup(testing.allocator, key) orelse return error.TestExpectedHit;
    testing.allocator.free(kept_sub);
    // The real paths still clear (`sub/` itself is not a cache file).
    try testing.expectEqual(cwasm_cache.ClearResult{ .removed = 1 }, try cwasm_cache.clear(testing.io, tc.path));
    try testing.expectEqual(cwasm_cache.ClearResult{ .removed = 1 }, try cwasm_cache.clear(testing.io, sub_path));
}

test "cwasm_cache: symlinked and non-regular entries are rejected" {
    var tc = try TmpCache.init();
    defer tc.deinit();
    const key = testKey(&core_wasm, .{}).?;
    const payload = fakeCwasm("planted");

    // A self-consistent entry outside the cache directory...
    const outside_path = try tc.sibling("outside");
    defer testing.allocator.free(outside_path);
    const outside: cwasm_cache.Cache = .{ .io = testing.io, .dir_path = outside_path, .identity = test_identity };
    try outside.store(key, &payload);
    const outside_hit = outside.lookup(testing.allocator, key) orelse return error.TestExpectedHit;
    testing.allocator.free(outside_hit);

    // ...symlinked into it under the entry name must not be followed.
    const c = tc.cache();
    try tc.makeTrustedDir();
    var name_buf: [70]u8 = undefined;
    const name = cwasm_cache.entryName(key, &name_buf);
    const target = try std.fmt.allocPrint(testing.allocator, "../outside/{s}", .{name});
    defer testing.allocator.free(target);
    var dir = try std.Io.Dir.cwd().openDir(testing.io, tc.path, .{});
    defer dir.close(testing.io);
    try dir.symLink(testing.io, target, name, .{});
    try testing.expect(c.lookup(testing.allocator, key) == null);

    // `store` replaces the symlink itself rather than writing through it.
    const fresh = fakeCwasm("fresh");
    try c.store(key, &fresh);
    const got = c.lookup(testing.allocator, key) orelse return error.TestExpectedHit;
    defer testing.allocator.free(got);
    try testing.expectEqualSlices(u8, &fresh, got);
    const still_outside = outside.lookup(testing.allocator, key) orelse return error.TestExpectedHit;
    defer testing.allocator.free(still_outside);
    try testing.expectEqualSlices(u8, &payload, still_outside);

    // A directory under the entry name is not a regular file.
    var key2 = key;
    key2[0] ^= 0xff;
    var name2_buf: [70]u8 = undefined;
    try dir.createDirPath(testing.io, cwasm_cache.entryName(key2, &name2_buf));
    try testing.expect(c.lookup(testing.allocator, key2) == null);

    // Neither is a FIFO, and opening one must not wait for a writer.
    var key3 = key;
    key3[1] ^= 0xff;
    var name3_buf: [70]u8 = undefined;
    try makeFifo(dir, cwasm_cache.entryName(key3, &name3_buf));
    try testing.expect(c.lookup(testing.allocator, key3) == null);
}

extern "c" fn mkfifoat(fd: c_int, path: [*:0]const u8, mode: std.c.mode_t) c_int;

fn makeFifo(dir: std.Io.Dir, name: []const u8) !void {
    var buf: [128]u8 = undefined;
    @memcpy(buf[0..name.len], name);
    buf[name.len] = 0;
    const path = buf[0..name.len :0];
    if (comptime builtin.os.tag == .linux) {
        const linux = std.os.linux;
        if (linux.errno(linux.mknodat(dir.handle, path, linux.S.IFIFO | 0o600, 0)) != .SUCCESS) return error.MakeFifoFailed;
    } else if (comptime builtin.os.tag.isDarwin()) {
        if (mkfifoat(dir.handle, path, 0o600) != 0) return error.MakeFifoFailed;
    } else return error.SkipZigTest;
}

test "cwasm_cache: group/other-writable directories and entries are rejected" {
    var tc = try TmpCache.init();
    defer tc.deinit();
    const c = tc.cache();
    const key = testKey(&core_wasm, .{}).?;
    const payload = fakeCwasm("shared");
    try c.store(key, &payload);

    try setMode(tc.path, 0o777);
    try testing.expect(c.lookup(testing.allocator, key) == null);
    try testing.expectError(error.InsecureCacheDir, c.store(key, &payload));
    try testing.expectError(error.InsecureCacheDir, cwasm_cache.clear(testing.io, tc.path));
    try setMode(tc.path, 0o1777);
    try testing.expect(c.lookup(testing.allocator, key) == null);
    try setMode(tc.path, 0o755);
    const readable = c.lookup(testing.allocator, key) orelse return error.TestExpectedHit;
    testing.allocator.free(readable);

    const entry = try tc.entryPath(key);
    defer testing.allocator.free(entry);
    try setMode(entry, 0o666);
    try testing.expect(c.lookup(testing.allocator, key) == null);
    try setMode(entry, 0o620);
    try testing.expect(c.lookup(testing.allocator, key) == null);
    try setMode(entry, 0o644);
    const restored = c.lookup(testing.allocator, key) orelse return error.TestExpectedHit;
    testing.allocator.free(restored);
}

test "cwasm_cache: directories owned by another user are rejected" {
    if (comptime !cwasm_cache.supported) return error.SkipZigTest;
    // `/` is root-owned; meaningless when the tests themselves run as root.
    if (effectiveUid() == 0) return error.SkipZigTest;
    try testing.expectError(error.InsecureCacheDir, cwasm_cache.openTrustedDir(testing.io, "/", .{}));
    try testing.expectError(error.InsecureCacheDir, cwasm_cache.clear(testing.io, "/"));
    const root_cache: cwasm_cache.Cache = .{ .io = testing.io, .dir_path = "/", .identity = test_identity };
    try testing.expectError(error.InsecureCacheDir, root_cache.store(testKey(&core_wasm, .{}).?, &fakeCwasm("x")));
}

test "cwasm_cache: unsupported platforms fail closed" {
    if (comptime cwasm_cache.supported) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}/cache", .{tmp.sub_path});
    defer testing.allocator.free(path);
    const c: cwasm_cache.Cache = .{ .io = testing.io, .dir_path = path, .identity = test_identity };
    const key = testKey(&core_wasm, .{}).?;
    try testing.expectError(error.Unsupported, c.store(key, &fakeCwasm("x")));
    try testing.expectError(error.Unsupported, cwasm_cache.clear(testing.io, path));
    try testing.expect(c.lookup(testing.allocator, key) == null);
    const compiled = try cwasm_cache.compileCoreWasm(testing.allocator, &c, &core_wasm, .{});
    defer testing.allocator.free(compiled.cwasm);
    try testing.expectEqual(cwasm_cache.Outcome.bypassed, compiled.outcome);
    try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(testing.io, path, .{}));
}
