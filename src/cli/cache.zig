//! `--cache[=DIR]` / `--cache-clear` flags (#1141) shared by `wamr run` and
//! `wamr serve`. Only `-Djit=true` builds accept them: AOT-only builds never
//! compile in-process, so there is nothing to cache.

const std = @import("std");
const wamr = @import("wamr");
const sandbox = @import("sandbox.zig");

const cwasm_cache = wamr.cwasm_cache;

pub const ParseOutcome = sandbox.ParseOutcome;

pub const CacheFlags = struct {
    /// `--cache` or `--cache=DIR` was given.
    enabled: bool = false,
    /// Directory from `--cache=DIR`; null selects `cwasm_cache.defaultDir`.
    dir: ?[]const u8 = null,
    /// `--cache-clear` was given.
    clear: bool = false,
};

/// Parse `--cache`, `--cache=DIR` or `--cache-clear`. `--cache` never
/// consumes the next argument (it would be ambiguous with the input file),
/// so a directory must use the `--cache=DIR` form.
pub fn tryParseArg(flags: *CacheFlags, args: []const []const u8, index: *usize) ParseOutcome {
    const arg = args[index.*];
    const is_clear = std.mem.eql(u8, arg, "--cache-clear") or std.mem.startsWith(u8, arg, "--cache-clear=");
    const is_cache = !is_clear and (std.mem.eql(u8, arg, "--cache") or std.mem.startsWith(u8, arg, "--cache="));
    if (!is_clear and !is_cache) return .not_matched;
    const name = if (is_clear) "--cache-clear" else "--cache";
    if (comptime !wamr.config.jit) {
        std.debug.print("error: {s} requires a `-Djit=true` build (in-process JIT, #852)\n", .{name});
        return .{ .err = 2 };
    }
    if (is_clear) {
        if (arg.len != name.len) {
            std.debug.print("error: --cache-clear does not take a value\n", .{});
            return .{ .err = 2 };
        }
        if (flags.clear) {
            std.debug.print("error: --cache-clear specified more than once\n", .{});
            return .{ .err = 2 };
        }
        flags.clear = true;
        return .matched;
    }
    if (flags.enabled) {
        std.debug.print("error: --cache specified more than once\n", .{});
        return .{ .err = 2 };
    }
    if (arg.len > name.len) {
        const dir = arg["--cache=".len..];
        if (dir.len == 0) {
            std.debug.print("error: --cache= requires a directory path (use bare --cache for the default)\n", .{});
            return .{ .err = 2 };
        }
        flags.dir = dir;
    }
    flags.enabled = true;
    return .matched;
}

fn debugEnabled() bool {
    return wamr.component_core_backend.debugAotEnabled();
}

/// Cache state for one `wamr run` / `wamr serve` invocation. Cache problems
/// never fail the run: they disable or bypass the cache, and are only
/// reported under `WAMR_AOT_DEBUG` (so guest stderr stays clean).
pub const Session = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    /// Resolved cache directory (owned); null when caching was not requested
    /// or no directory could be resolved.
    dir_path: ?[]u8 = null,
    identity: ?[]u8 = null,
    cache: ?cwasm_cache.Cache = null,
    /// `--cache-clear` was given.
    clear: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        environ_map: *const std.process.Environ.Map,
        flags: CacheFlags,
    ) Session {
        var self: Session = .{ .allocator = allocator, .io = io, .clear = flags.clear };
        if (comptime !wamr.config.jit) return self;
        if (!flags.enabled and !flags.clear) return self;
        self.dir_path = if (flags.dir) |d|
            allocator.dupe(u8, d) catch null
        else
            cwasm_cache.defaultDir(allocator, environ_map) catch |err| blk: {
                if (debugEnabled())
                    std.debug.print("wamr: cwasm cache disabled: no default cache directory ({s}); pass --cache=DIR\n", .{@errorName(err)});
                break :blk null;
            };
        if (!flags.enabled) return self;
        const dir = self.dir_path orelse return self;
        if (comptime !cwasm_cache.supported) {
            if (debugEnabled())
                std.debug.print("wamr: cwasm cache disabled: cache file ownership cannot be verified on this platform\n", .{});
            return self;
        }
        var buf: [cwasm_cache.identity_buf_len]u8 = undefined;
        const identity = cwasm_cache.hostIdentity(io, &buf) orelse {
            if (debugEnabled())
                std.debug.print("wamr: cwasm cache disabled: cannot identify the running executable\n", .{});
            return self;
        };
        self.identity = allocator.dupe(u8, identity) catch return self;
        self.cache = .{ .io = io, .dir_path = dir, .identity = self.identity.? };
        return self;
    }

    pub fn deinit(self: *Session) void {
        if (self.dir_path) |d| self.allocator.free(d);
        if (self.identity) |s| self.allocator.free(s);
        self.* = undefined;
    }

    /// The cache to hand to `cwasm_cache.compileCoreWasm` /
    /// `precompileComponentInMemoryCached`, or null when disabled.
    pub fn handle(self: *const Session) ?*const cwasm_cache.Cache {
        return if (self.cache) |*c| c else null;
    }

    /// Execute `--cache-clear`, if given, before anything is compiled. With
    /// no input file clearing is the whole command: it prints a summary and
    /// returns the exit code. Otherwise returns null and the run continues.
    pub fn handleClear(self: *const Session, has_input: bool) ?u8 {
        if (!self.clear) return null;
        const cleared = self.runClear(!has_input);
        if (has_input) return null;
        return if (cleared) 0 else 1;
    }

    /// `report` prints a summary. Returns false when the directory could not
    /// be resolved/opened or an entry survived.
    fn runClear(self: *const Session, report: bool) bool {
        const verbose = report or debugEnabled();
        const dir = self.dir_path orelse {
            if (verbose)
                std.debug.print("error: --cache-clear: no cache directory (set HOME or XDG_CACHE_HOME, or pass --cache=DIR)\n", .{});
            return false;
        };
        const result = cwasm_cache.clear(self.io, dir) catch |err| {
            if (verbose) switch (err) {
                error.InsecureCacheDir => std.debug.print("error: --cache-clear: refusing to clear '{s}': it must be owned by you, not group/other-writable, and reached without symlinks\n", .{dir}),
                error.Unsupported => std.debug.print("error: --cache-clear: the cwasm cache is not supported on this platform\n", .{}),
                error.CacheDirUnavailable => std.debug.print("error: --cache-clear: cannot open cache directory '{s}'\n", .{dir}),
            };
            return false;
        };
        if (verbose) std.debug.print("wamr: removed {d} cached .cwasm file(s) from {s}\n", .{ result.removed, dir });
        if (result.failed != 0) {
            if (verbose) std.debug.print("error: --cache-clear: could not remove {d} file(s) from {s}\n", .{ result.failed, dir });
            return false;
        }
        return true;
    }

    pub fn reportCore(self: *const Session, path: []const u8, compiled: cwasm_cache.Compiled) void {
        if (!debugEnabled()) return;
        const dir = if (self.cache) |c| c.dir_path else return;
        switch (compiled.outcome) {
            .disabled => {},
            .bypassed => std.debug.print("wamr: cwasm cache bypassed for {s} (compile not cacheable)\n", .{path}),
            .hit => std.debug.print("wamr: cwasm cache hit for {s} ({s})\n", .{ path, dir }),
            .stored => std.debug.print("wamr: cwasm cache miss for {s}; stored in {s}\n", .{ path, dir }),
            .store_failed => std.debug.print("wamr: cwasm cache miss for {s}; store in {s} failed: {s}\n", .{
                path, dir, if (compiled.store_error) |e| @errorName(e) else "unknown",
            }),
        }
    }

    pub fn reportComponent(self: *const Session, path: []const u8, stats: cwasm_cache.Stats) void {
        if (!debugEnabled()) return;
        const dir = if (self.cache) |c| c.dir_path else return;
        std.debug.print("wamr: cwasm cache for {s}: {d} hit, {d} stored, {d} store failed, {d} bypassed ({s})\n", .{
            path, stats.hits, stats.stored, stats.store_failed, stats.bypassed, dir,
        });
    }
};

pub const usage_options = if (wamr.config.jit)
    \\  --cache[=DIR]            Reuse in-process JIT output across runs. Compiled
    \\                           `.cwasm` code is kept in a content-keyed cache
    \\                           (SHA-256 of the input bytes, compiler build and
    \\                           compile options). DIR defaults to
    \\                           $XDG_CACHE_HOME/wamr/cwasm, else
    \\                           ~/Library/Caches/wamr/cwasm (macOS),
    \\                           ~/.cache/wamr/cwasm, or %LOCALAPPDATA%\wamr\cwasm.
    \\                           DIR must be owned by you, not group/other-
    \\                           writable, and reached without symlinks, or
    \\                           the cache is skipped; on Windows (ACLs are not
    \\                           verified) it is always skipped. Corrupt or
    \\                           stale entries and cache I/O errors fall back
    \\                           to a normal compile. Use the
    \\                           `--cache=DIR` form: an argument after a bare
    \\                           `--cache` is taken as the input file.
    \\  --cache-clear            Delete cached `.cwasm` files from the cache
    \\                           directory (--cache=DIR when given, else the
    \\                           default) before running; the same ownership
    \\                           and symlink rules apply, so an untrusted
    \\                           directory is never cleared. With no input
    \\                           file, clear and exit.
    \\
else
    "";

// ── Unit tests ──────────────────────────────────────────────────────────────

const testing = std.testing;

fn parseAll(flags: *CacheFlags, args: []const []const u8) ParseOutcome {
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const outcome = tryParseArg(flags, args, &i);
        if (outcome != .matched) return outcome;
    }
    return .matched;
}

test "cache flags: --cache, --cache=DIR and --cache-clear" {
    if (comptime !wamr.config.jit) {
        var flags: CacheFlags = .{};
        try testing.expectEqual(ParseOutcome{ .err = 2 }, parseAll(&flags, &.{"--cache"}));
        try testing.expectEqual(ParseOutcome{ .err = 2 }, parseAll(&flags, &.{"--cache-clear"}));
        return;
    }
    var bare: CacheFlags = .{};
    try testing.expectEqual(ParseOutcome.matched, parseAll(&bare, &.{"--cache"}));
    try testing.expect(bare.enabled and bare.dir == null and !bare.clear);

    var with_dir: CacheFlags = .{};
    try testing.expectEqual(ParseOutcome.matched, parseAll(&with_dir, &.{ "--cache-clear", "--cache=/tmp/wamr-cache" }));
    try testing.expect(with_dir.enabled and with_dir.clear);
    try testing.expectEqualStrings("/tmp/wamr-cache", with_dir.dir.?);

    // `--cache` must not swallow the following input path.
    var no_consume: CacheFlags = .{};
    var i: usize = 0;
    try testing.expectEqual(ParseOutcome.matched, tryParseArg(&no_consume, &.{ "--cache", "foo.wasm" }, &i));
    try testing.expectEqual(@as(usize, 0), i);
}

test "cache flags: rejects empty dir, duplicates, values on --cache-clear, and leaves other flags alone" {
    var flags: CacheFlags = .{};
    var i: usize = 0;
    try testing.expectEqual(ParseOutcome.not_matched, tryParseArg(&flags, &.{"--cachedir"}, &i));
    try testing.expectEqual(ParseOutcome.not_matched, tryParseArg(&flags, &.{"--fuel=1"}, &i));
    if (comptime !wamr.config.jit) return;
    var empty: CacheFlags = .{};
    try testing.expectEqual(ParseOutcome{ .err = 2 }, parseAll(&empty, &.{"--cache="}));
    var dup: CacheFlags = .{};
    try testing.expectEqual(ParseOutcome{ .err = 2 }, parseAll(&dup, &.{ "--cache", "--cache=/x" }));
    var dup_clear: CacheFlags = .{};
    try testing.expectEqual(ParseOutcome{ .err = 2 }, parseAll(&dup_clear, &.{ "--cache-clear", "--cache-clear" }));
    var valued: CacheFlags = .{};
    try testing.expectEqual(ParseOutcome{ .err = 2 }, parseAll(&valued, &.{"--cache-clear=yes"}));
}
