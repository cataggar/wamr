//! Content-keyed on-disk `.cwasm` compilation cache (#1141).
//!
//! The in-process JIT (`-Djit=true`) recompiles every core module on each
//! `wamr run` / `wamr serve`. This module lets a caller persist the emitted
//! `.cwasm` bytes so a repeat run of the same input with the same compiler
//! and compile options skips straight to the AOT loader.
//!
//! ## Key
//!
//! `cacheKey` is a SHA-256 over:
//!   * the caller-supplied compiler identity (`hostIdentity` for the CLI:
//!     `config.version` plus the running executable's size, mtime and
//!     inode, so any rebuild of the compiler invalidates the cache);
//!   * built-in identity: `config.version`, `emit_aot.aot_version`, the Zig
//!     version, optimize mode, host target triple and CPU model;
//!   * every `PrecompileOptions` field that can change the emitted bytes
//!     (target arch/ABI, `optimize`, pass preset, JIT tier, fuel/cancel
//!     points, verify mode, tail-duplication limits);
//!   * the exact input core-module bytes.
//!
//! Codegen choices the compiler derives internally rather than taking as
//! options (`guard_page_bounds_elision` from the host OS/pointer width and
//! the module's memory kinds; `native_fuel` from the unikraft build, which
//! never caches) are therefore covered by the host triple and input bytes.
//!
//! Options whose effects cannot be reproduced from a cached artifact
//! (lazy-JIT sidecars, compile budgets/metrics, diagnostics that write
//! sidecars or logs, baseline lazy masks, an active `aot_bisect.global`
//! spec) make the compile uncacheable: `cacheKey` returns null and
//! `compileCoreWasm` compiles without touching the cache. A comptime check
//! below forces every new `PrecompileOptions` field to be classified.
//!
//! ## Entry format and integrity
//!
//! Each entry is `<64-hex-key>.cwasm` in the cache directory: an 88-byte
//! header (magic, format version, `aot_version`, key, payload length,
//! payload SHA-256) followed by the `.cwasm` payload. `lookup` rejects any
//! entry whose header, key, length, digest or AOT magic/version does not
//! match, so truncated, corrupt or misnamed files degrade to a miss. `store`
//! writes `<key>.cwasm.tmp-<random>` and renames it over the final name, so
//! readers only ever observe complete entries.
//!
//! The integrity digest detects corruption, not tampering: the cache
//! directory must only be writable by the user running `wamr` (the default
//! directory is created with mode 0700 and entries with mode 0600).

const std = @import("std");
const builtin = @import("builtin");
const aot_compile = @import("aot_compile.zig");
const aot_bisect = @import("../compiler/aot_bisect.zig");
const codegen_cache = @import("../compiler/codegen_cache.zig");
const emit_aot = @import("../compiler/emit_aot.zig");
const passes = @import("../compiler/ir/passes.zig");
const config = @import("../config.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;

pub const PrecompileOptions = aot_compile.PrecompileOptions;
pub const PrecompileError = aot_compile.PrecompileError;

/// Bumped whenever the key derivation or entry layout changes.
pub const format_version: u32 = 1;
pub const entry_magic = "WAMRCWC\x00".*;
pub const entry_extension = ".cwasm";
const temp_infix = ".tmp-";
/// Matches `codegen_cache.max_cache_file_bytes`: refuse pathological entries.
pub const max_entry_bytes: usize = 256 * 1024 * 1024;
pub const header_len: usize = entry_magic.len + 4 + 4 + key_len + 8 + key_len;

pub const key_len = Sha256.digest_length;
pub const Key = [key_len]u8;

const key_hex_len = key_len * 2;
const entry_name_len = key_hex_len + entry_extension.len;
const temp_suffix_hex_len = 16;
const temp_name_len = entry_name_len + temp_infix.len + temp_suffix_hex_len;

/// Recommended buffer size for `hostIdentity`.
pub const identity_buf_len = 256;

const Permissions = std.Io.File.Permissions;
const dir_permissions: Permissions = if (@hasDecl(Permissions, "fromMode")) .fromMode(0o700) else .default_dir;
const file_permissions: Permissions = if (@hasDecl(Permissions, "fromMode")) .fromMode(0o600) else .default_file;

// Every `PrecompileOptions` field must be classified so new compile options
// cannot silently produce a stale cache hit.
const keyed_option_fields = [_][]const u8{
    "target_arch",      "optimize",      "pass_preset", "verify_mode",
    "tail_duplication", "cancel_points", "fuel_points", "jit_tier",
};
const uncacheable_option_fields = [_][]const u8{
    "control",            "metrics",                   "lazy_jit",     "pass_timing",
    "analysis_timing",    "codegen_timing",            "spill_metric", "frame_attribution",
    "baseline_lazy_skip", "baseline_lazy_entry_stubs",
};
/// `module_idx` only selects bisect/diagnostic filters (both uncacheable
/// when active); `cache_dir` is ignored by `compileCoreWasm`;
/// `lazy_defer_passes` only applies with `lazy_jit`; `tier1_threshold` is
/// consumed at instantiation, not compile time.
const ignored_option_fields = [_][]const u8{ "cache_dir", "module_idx", "lazy_defer_passes", "tier1_threshold" };

comptime {
    @setEvalBranchQuota(10_000);
    for (@typeInfo(PrecompileOptions).@"struct".field_names) |name| {
        if (!nameIn(name, &keyed_option_fields) and
            !nameIn(name, &uncacheable_option_fields) and
            !nameIn(name, &ignored_option_fields))
        {
            @compileError("cwasm_cache: classify PrecompileOptions." ++ name ++ " for the cache key");
        }
    }
    for (@typeInfo(passes.TailDuplicationOptions).@"struct".field_names) |name| {
        if (!nameIn(name, &.{ "skip", "max_blocks", "max_instructions", "max_work", "log" }))
            @compileError("cwasm_cache: classify TailDuplicationOptions." ++ name ++ " for the cache key");
    }
}

fn nameIn(comptime name: []const u8, comptime names: []const []const u8) bool {
    for (names) |n| if (std.mem.eql(u8, n, name)) return true;
    return false;
}

/// True when a compile with `opts` can be served from / stored to the cache.
pub fn isCacheable(opts: PrecompileOptions) bool {
    if (comptime config.unikraft_jit) return false;
    if (opts.control != null or opts.metrics != null or opts.lazy_jit) return false;
    if (opts.pass_timing.enabled or opts.analysis_timing.enabled or opts.codegen_timing.enabled or
        opts.spill_metric.enabled or opts.frame_attribution.enabled or opts.tail_duplication.log)
        return false;
    if (opts.baseline_lazy_skip.len != 0 or opts.baseline_lazy_entry_stubs.len != 0) return false;
    if (!aot_bisect.global.isEmpty()) return false;
    return true;
}

const KeyHasher = struct {
    h: Sha256,

    fn bytes(self: *KeyHasher, b: []const u8) void {
        self.int(u64, b.len);
        self.h.update(b);
    }
    fn int(self: *KeyHasher, comptime T: type, v: T) void {
        var buf: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &buf, v, .little);
        self.h.update(&buf);
    }
    fn flag(self: *KeyHasher, v: bool) void {
        self.int(u8, @intFromBool(v));
    }
};

/// Content key for compiling `wasm_bytes` with `opts` under compiler
/// `identity`, or null when `opts` is not cacheable (see `isCacheable`).
pub fn cacheKey(identity: []const u8, wasm_bytes: []const u8, opts: PrecompileOptions) ?Key {
    if (!isCacheable(opts)) return null;
    var k: KeyHasher = .{ .h = Sha256.init(.{}) };
    k.h.update("wamr-cwasm-cache\x00");
    k.int(u32, format_version);
    k.bytes(identity);
    k.bytes(config.version);
    k.int(u32, emit_aot.aot_version);
    k.bytes(builtin.zig_version_string);
    k.bytes(@tagName(builtin.mode));
    k.bytes(@tagName(builtin.cpu.arch));
    k.bytes(@tagName(builtin.os.tag));
    k.bytes(@tagName(builtin.abi));
    k.bytes(builtin.cpu.model.name);
    k.bytes(@tagName(opts.target_arch));
    k.bytes(@tagName(codegen_cache.TargetAbi.forHost(opts.target_arch)));
    k.flag(opts.optimize);
    k.bytes(@tagName(opts.pass_preset));
    k.bytes(@tagName(opts.jit_tier));
    k.flag(opts.fuel_points);
    k.flag(opts.cancel_points);
    k.bytes(@tagName(opts.verify_mode));
    k.flag(opts.tail_duplication.skip);
    k.int(u64, opts.tail_duplication.max_blocks);
    k.int(u64, opts.tail_duplication.max_instructions);
    k.int(u64, opts.tail_duplication.max_work);
    k.bytes(wasm_bytes);
    var out: Key = undefined;
    k.h.final(&out);
    return out;
}

/// Compiler identity for the running executable: `config.version` plus the
/// executable's size, mtime and inode. Returns null when the executable
/// cannot be inspected; callers should then disable the cache rather than
/// risk reusing code from a different compiler build.
pub fn hostIdentity(io: std.Io, buf: []u8) ?[]const u8 {
    const exe = std.process.openExecutable(io, .{}) catch return null;
    defer exe.close(io);
    const st = exe.stat(io) catch return null;
    return std.fmt.bufPrint(buf, "wamr {s};exe size={d} mtime={d} inode={d}", .{
        config.version, st.size, st.mtime.nanoseconds, st.inode,
    }) catch null;
}

pub const DefaultDirError = error{ NoCacheDir, OutOfMemory };

/// Platform default cache directory:
///   * Windows: `%LOCALAPPDATA%\wamr\cwasm`
///   * elsewhere: `$XDG_CACHE_HOME/wamr/cwasm` when set to an absolute path,
///     else `~/Library/Caches/wamr/cwasm` (macOS) / `~/.cache/wamr/cwasm`.
pub fn defaultDir(allocator: std.mem.Allocator, environ_map: *const std.process.Environ.Map) DefaultDirError![]u8 {
    if (comptime builtin.os.tag == .windows) {
        const base = nonEmpty(environ_map.get("LOCALAPPDATA")) orelse return error.NoCacheDir;
        return std.fs.path.join(allocator, &.{ base, "wamr", "cwasm" });
    }
    if (nonEmpty(environ_map.get("XDG_CACHE_HOME"))) |xdg| {
        if (std.fs.path.isAbsolute(xdg)) return std.fs.path.join(allocator, &.{ xdg, "wamr", "cwasm" });
    }
    const home = nonEmpty(environ_map.get("HOME")) orelse return error.NoCacheDir;
    if (comptime builtin.os.tag.isDarwin())
        return std.fs.path.join(allocator, &.{ home, "Library", "Caches", "wamr", "cwasm" });
    return std.fs.path.join(allocator, &.{ home, ".cache", "wamr", "cwasm" });
}

fn nonEmpty(v: ?[]const u8) ?[]const u8 {
    const s = v orelse return null;
    return if (s.len == 0) null else s;
}

/// File name of the entry for `key` (`<64-hex>.cwasm`).
pub fn entryName(key: Key, buf: *[entry_name_len]u8) []const u8 {
    const hex = std.fmt.bytesToHex(key, .lower);
    @memcpy(buf[0..key_hex_len], &hex);
    @memcpy(buf[key_hex_len..], entry_extension);
    return buf;
}

/// True for names this cache owns (entries and interrupted temp files);
/// `clear` never touches anything else in the directory.
pub fn isCacheFileName(name: []const u8) bool {
    if (name.len < entry_name_len) return false;
    if (!isLowerHex(name[0..key_hex_len])) return false;
    if (!std.mem.eql(u8, name[key_hex_len..entry_name_len], entry_extension)) return false;
    const rest = name[entry_name_len..];
    if (rest.len == 0) return true;
    return rest.len == temp_infix.len + temp_suffix_hex_len and
        std.mem.startsWith(u8, rest, temp_infix) and
        isLowerHex(rest[temp_infix.len..]);
}

fn isLowerHex(s: []const u8) bool {
    for (s) |c| switch (c) {
        '0'...'9', 'a'...'f' => {},
        else => return false,
    };
    return true;
}

fn looksLikeCwasm(bytes: []const u8) bool {
    return bytes.len >= 8 and
        std.mem.readInt(u32, bytes[0..4], .little) == emit_aot.aot_magic and
        std.mem.readInt(u32, bytes[4..8], .little) == emit_aot.aot_version;
}

fn encodeHeader(key: Key, payload: []const u8) [header_len]u8 {
    var h: [header_len]u8 = undefined;
    var off: usize = 0;
    @memcpy(h[off..][0..entry_magic.len], &entry_magic);
    off += entry_magic.len;
    std.mem.writeInt(u32, h[off..][0..4], format_version, .little);
    off += 4;
    std.mem.writeInt(u32, h[off..][0..4], emit_aot.aot_version, .little);
    off += 4;
    @memcpy(h[off..][0..key_len], &key);
    off += key_len;
    std.mem.writeInt(u64, h[off..][0..8], payload.len, .little);
    off += 8;
    Sha256.hash(payload, h[off..][0..key_len], .{});
    return h;
}

const DecodedHeader = struct { payload_len: u64, digest: Key };

fn decodeHeader(h: *const [header_len]u8, key: Key) ?DecodedHeader {
    var off: usize = 0;
    if (!std.mem.eql(u8, h[off..][0..entry_magic.len], &entry_magic)) return null;
    off += entry_magic.len;
    if (std.mem.readInt(u32, h[off..][0..4], .little) != format_version) return null;
    off += 4;
    if (std.mem.readInt(u32, h[off..][0..4], .little) != emit_aot.aot_version) return null;
    off += 4;
    if (!std.mem.eql(u8, h[off..][0..key_len], &key)) return null;
    off += key_len;
    const payload_len = std.mem.readInt(u64, h[off..][0..8], .little);
    off += 8;
    return .{ .payload_len = payload_len, .digest = h[off..][0..key_len].* };
}

pub const StoreError = error{ PayloadTooLarge, CacheDirUnavailable, WriteFailed, RenameFailed };

pub const ClearResult = struct {
    removed: usize = 0,
    failed: usize = 0,
};

pub const ClearError = error{CacheDirUnavailable};

/// A cache directory plus the compiler identity mixed into every key.
/// Both slices are borrowed and must outlive the `Cache`.
pub const Cache = struct {
    io: std.Io,
    dir_path: []const u8,
    identity: []const u8,

    /// Returns the verified `.cwasm` payload for `key` (owned by
    /// `allocator`), or null on a miss. Every failure mode — missing
    /// directory or file, I/O error, OOM, size cap, bad header, key or
    /// digest mismatch, non-`.cwasm` payload — is reported as a miss.
    pub fn lookup(self: *const Cache, allocator: std.mem.Allocator, key: Key) ?[]u8 {
        var name_buf: [entry_name_len]u8 = undefined;
        const name = entryName(key, &name_buf);
        var dir = std.Io.Dir.cwd().openDir(self.io, self.dir_path, .{}) catch return null;
        defer dir.close(self.io);
        const file = dir.openFile(self.io, name, .{ .allow_directory = false }) catch return null;
        defer file.close(self.io);
        const file_len = file.length(self.io) catch return null;
        if (file_len < header_len or file_len - header_len > max_entry_bytes) return null;
        var header: [header_len]u8 = undefined;
        const got_header = file.readPositionalAll(self.io, &header, 0) catch return null;
        if (got_header != header_len) return null;
        const decoded = decodeHeader(&header, key) orelse return null;
        if (decoded.payload_len != file_len - header_len) return null;
        const payload = allocator.alloc(u8, @intCast(decoded.payload_len)) catch return null;
        const got_payload = file.readPositionalAll(self.io, payload, header_len) catch {
            allocator.free(payload);
            return null;
        };
        var digest: Key = undefined;
        if (got_payload == payload.len) Sha256.hash(payload, &digest, .{});
        if (got_payload != payload.len or !std.mem.eql(u8, &digest, &decoded.digest) or !looksLikeCwasm(payload)) {
            allocator.free(payload);
            return null;
        }
        return payload;
    }

    /// Atomically publish `cwasm` under `key`, creating the directory if
    /// needed. Concurrent writers of the same key are safe: each writes a
    /// private temp file and the last rename wins with a complete entry.
    pub fn store(self: *const Cache, key: Key, cwasm: []const u8) StoreError!void {
        if (cwasm.len > max_entry_bytes) return error.PayloadTooLarge;
        const cwd = std.Io.Dir.cwd();
        _ = cwd.createDirPathStatus(self.io, self.dir_path, dir_permissions) catch return error.CacheDirUnavailable;
        var dir = cwd.openDir(self.io, self.dir_path, .{}) catch return error.CacheDirUnavailable;
        defer dir.close(self.io);

        var name_buf: [entry_name_len]u8 = undefined;
        const name = entryName(key, &name_buf);
        var random: [temp_suffix_hex_len / 2]u8 = undefined;
        self.io.random(&random);
        var temp_buf: [temp_name_len]u8 = undefined;
        @memcpy(temp_buf[0..entry_name_len], name);
        @memcpy(temp_buf[entry_name_len..][0..temp_infix.len], temp_infix);
        @memcpy(temp_buf[entry_name_len + temp_infix.len ..], &std.fmt.bytesToHex(random, .lower));
        const temp_name: []const u8 = &temp_buf;

        const file = dir.createFile(self.io, temp_name, .{ .exclusive = true, .permissions = file_permissions }) catch
            return error.WriteFailed;
        var file_open = true;
        var published = false;
        defer {
            if (file_open) file.close(self.io);
            if (!published) dir.deleteFile(self.io, temp_name) catch {};
        }
        const header = encodeHeader(key, cwasm);
        file.writePositionalAll(self.io, &header, 0) catch return error.WriteFailed;
        file.writePositionalAll(self.io, cwasm, header_len) catch return error.WriteFailed;
        file.close(self.io);
        file_open = false;
        dir.rename(temp_name, dir, name, self.io) catch return error.RenameFailed;
        published = true;
    }
};

/// Delete every cache-owned file (see `isCacheFileName`) in `dir_path`.
/// A missing directory is an empty cache. Other files and subdirectories
/// are left untouched, so pointing `--cache=DIR` at a shared directory is
/// safe to clear.
pub fn clear(io: std.Io, dir_path: []const u8) ClearError!ClearResult {
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return .{},
        else => return error.CacheDirUnavailable,
    };
    defer dir.close(io);
    var result: ClearResult = .{};
    // Some filesystems may skip entries when the directory is modified
    // during iteration; rescan until a pass deletes nothing.
    var pass: usize = 0;
    while (pass < 8) : (pass += 1) {
        var removed_this_pass: usize = 0;
        var failed_this_pass: usize = 0;
        var it = dir.iterate();
        while (it.next(io) catch return error.CacheDirUnavailable) |entry| {
            if (entry.kind == .directory or !isCacheFileName(entry.name)) continue;
            if (dir.deleteFile(io, entry.name)) |_| {
                removed_this_pass += 1;
            } else |err| switch (err) {
                error.FileNotFound => {},
                else => failed_this_pass += 1,
            }
        }
        result.removed += removed_this_pass;
        result.failed = failed_this_pass;
        if (removed_this_pass == 0) break;
    }
    return result;
}

pub const Outcome = enum {
    /// No cache was supplied.
    disabled,
    /// A cache was supplied but `opts` are not cacheable.
    bypassed,
    hit,
    /// Miss; the fresh compile was published.
    stored,
    /// Miss; publishing failed (see `Compiled.store_error`). The returned
    /// bytes are still a valid fresh compile.
    store_failed,
};

pub const Compiled = struct {
    /// `.cwasm` bytes owned by the caller's allocator.
    cwasm: []u8,
    outcome: Outcome,
    store_error: ?StoreError = null,
};

/// Aggregate per-core outcomes (component compiles).
pub const Stats = struct {
    hits: u32 = 0,
    stored: u32 = 0,
    store_failed: u32 = 0,
    bypassed: u32 = 0,

    pub fn record(self: *Stats, outcome: Outcome) void {
        switch (outcome) {
            .disabled => {},
            .bypassed => self.bypassed += 1,
            .hit => self.hits += 1,
            .stored => self.stored += 1,
            .store_failed => self.store_failed += 1,
        }
    }
};

/// Cache-aware `aot_compile.compileCoreWasm`: serve `wasm_bytes` from
/// `cache` when a verified entry exists, otherwise compile and publish.
/// Cache problems never fail the call; only compile errors propagate.
pub fn compileCoreWasm(
    allocator: std.mem.Allocator,
    cache: ?*const Cache,
    wasm_bytes: []const u8,
    opts: PrecompileOptions,
) PrecompileError!Compiled {
    const c = cache orelse return .{
        .cwasm = try aot_compile.compileCoreWasm(allocator, wasm_bytes, opts),
        .outcome = .disabled,
    };
    const key = cacheKey(c.identity, wasm_bytes, opts) orelse return .{
        .cwasm = try aot_compile.compileCoreWasm(allocator, wasm_bytes, opts),
        .outcome = .bypassed,
    };
    if (c.lookup(allocator, key)) |cwasm| return .{ .cwasm = cwasm, .outcome = .hit };
    const cwasm = try aot_compile.compileCoreWasm(allocator, wasm_bytes, opts);
    c.store(key, cwasm) catch |err| return .{ .cwasm = cwasm, .outcome = .store_failed, .store_error = err };
    return .{ .cwasm = cwasm, .outcome = .stored };
}
