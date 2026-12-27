//! Content-keyed on-disk `.cwasm` compilation cache (#1141).
//!
//! The in-process JIT (`-Djit=true`) recompiles every core module on each
//! `zamr run` / `zamr serve`. This module lets a caller persist the emitted
//! `.cwasm` bytes so a repeat run of the same input with the same compiler
//! and compile options skips straight to the AOT loader.
//!
//! ## Key
//!
//! `cacheKey` is a SHA-256 over:
//!   * `compiler_build_id`: a build-time digest of the zamr sources
//!     (`build.zig` hashes `src/`, `build.zig` and `build.zig.zon`) plus
//!     every build option, baked into whatever binary or library links the
//!     compiler, so upgrading or rebuilding zamr under an unchanged host
//!     application still invalidates the cache;
//!   * the caller-supplied identity (`hostIdentity` for the CLI:
//!     `config.version` plus the running executable's size, mtime and
//!     inode);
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
//! ## Trust
//!
//! The integrity digest detects corruption, not tampering, so the cache only
//! trusts files that nobody else could have planted. Every operation opens
//! the cache directory one path component at a time without following
//! symlinks (a symlinked component is rejected) and requires the directory
//! itself to be owned by the effective user and not group/other-writable;
//! entries are opened without following symlinks or blocking (so a FIFO
//! cannot stall a lookup) and must be regular files
//! with the same owner and mode rules. Missing directories are created with
//! mode 0700 and entries with mode 0600. An untrusted directory makes
//! `lookup` miss and `store` fail with `error.InsecureCacheDir`.
//!
//! Ownership and mode bits are only checked where they are the whole access
//! story (`supported`: Linux and Darwin). Elsewhere — notably Windows, whose
//! ACLs are not inspected — the cache fails closed: `lookup` always misses,
//! `store` returns `error.Unsupported`, and `compileCoreWasm` compiles
//! without caching.

const std = @import("std");
const builtin = @import("builtin");
const aot_compile = @import("aot_compile.zig");
const aot_bisect = @import("../compiler/aot_bisect.zig");
const codegen_cache = @import("../compiler/codegen_cache.zig");
const emit_aot = @import("../compiler/emit_aot.zig");
const passes = @import("../compiler/ir/passes.zig");
const types = @import("../runtime/common/types.zig");
const config = @import("../config.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;

pub const PrecompileOptions = aot_compile.PrecompileOptions;
pub const PrecompileError = aot_compile.PrecompileError;

/// Bumped whenever the key derivation or entry layout changes.
pub const format_version: u32 = 1;
pub const entry_magic = "ZAMRCWC\x00".*;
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

/// True where ownership and permissions of cache files can be verified (see
/// "Trust" above). On other targets the cache fails closed.
pub const supported = builtin.os.tag == .linux or builtin.os.tag.isDarwin();

/// Identity of the compiler code linked into this binary or library. Empty
/// when zamr was built without its `build.zig` (no source digest), which
/// disables caching unless the embedder sets `Cache.compiler_id`.
pub const compiler_build_id: []const u8 = if (config.compiler_source_digest.len == 0)
    ""
else
    "src=" ++ config.compiler_source_digest ++ ";options=" ++ config.build_options_fingerprint;

const Permissions = std.Io.File.Permissions;
const dir_permissions: Permissions = if (@hasDecl(Permissions, "fromMode")) .fromMode(0o700) else .default_dir;
const file_permissions: Permissions = if (@hasDecl(Permissions, "fromMode")) .fromMode(0o600) else .default_file;

// Every `PrecompileOptions` field must be classified so new compile options
// cannot silently produce a stale cache hit.
const keyed_option_fields = [_][]const u8{
    "target_arch",      "optimize",      "pass_preset", "verify_mode",
    "tail_duplication", "cancel_points", "fuel_points", "jit_tier",
    "osr",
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
const ignored_option_fields = [_][]const u8{ "cache_dir", "module_idx", "lazy_defer_passes", "tier1_threshold", "jobs" };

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

/// Content key for compiling `wasm_bytes` with `opts` under compiler build
/// `compiler_id` (normally `compiler_build_id`) and caller `identity`, or
/// null when `opts` is not cacheable (see `isCacheable`) or `compiler_id`
/// is empty.
pub fn cacheKey(compiler_id: []const u8, identity: []const u8, wasm_bytes: []const u8, opts: PrecompileOptions) ?Key {
    if (compiler_id.len == 0 or !isCacheable(opts)) return null;
    var k: KeyHasher = .{ .h = Sha256.init(.{}) };
    k.h.update("zamr-cwasm-cache\x00");
    k.int(u32, format_version);
    k.bytes(compiler_id);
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
    // Only whether polls are emitted; `force` is consumed at instantiation.
    k.flag(opts.osr != .off);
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
    return std.fmt.bufPrint(buf, "zamr {s};exe size={d} mtime={d} inode={d}", .{
        config.version, st.size, st.mtime.nanoseconds, st.inode,
    }) catch null;
}

pub const DefaultDirError = error{ NoCacheDir, OutOfMemory };

/// Platform default cache directory:
///   * Windows: `%LOCALAPPDATA%\zamr\cwasm`
///   * elsewhere: `$XDG_CACHE_HOME/zamr/cwasm` when set to an absolute path,
///     else `~/Library/Caches/zamr/cwasm` (macOS) / `~/.cache/zamr/cwasm`.
pub fn defaultDir(allocator: std.mem.Allocator, environ_map: *const std.process.Environ.Map) DefaultDirError![]u8 {
    if (comptime builtin.os.tag == .windows) {
        const base = nonEmpty(environ_map.get("LOCALAPPDATA")) orelse return error.NoCacheDir;
        return std.fs.path.join(allocator, &.{ base, "zamr", "cwasm" });
    }
    if (nonEmpty(environ_map.get("XDG_CACHE_HOME"))) |xdg| {
        if (std.fs.path.isAbsolute(xdg)) return std.fs.path.join(allocator, &.{ xdg, "zamr", "cwasm" });
    }
    const home = nonEmpty(environ_map.get("HOME")) orelse return error.NoCacheDir;
    if (comptime builtin.os.tag.isDarwin())
        return std.fs.path.join(allocator, &.{ home, "Library", "Caches", "zamr", "cwasm" });
    return std.fs.path.join(allocator, &.{ home, ".cache", "zamr", "cwasm" });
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
        types.isSupportedAotVersion(std.mem.readInt(u32, bytes[4..8], .little));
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

pub const StoreError = error{ PayloadTooLarge, Unsupported, InsecureCacheDir, CacheDirUnavailable, WriteFailed, RenameFailed };

pub const ClearResult = struct {
    removed: usize = 0,
    failed: usize = 0,
};

pub const ClearError = error{ Unsupported, InsecureCacheDir, CacheDirUnavailable };

pub const OpenDirError = error{ Unsupported, NotFound, InsecureCacheDir, CacheDirUnavailable };

const s_ifmt: u32 = 0o170000;
const s_ifdir: u32 = 0o040000;
const s_ifreg: u32 = 0o100000;
const group_other_write: u32 = 0o022;

const Owner = struct { uid: u32, mode: u32 };

fn fdOwner(fd: std.posix.fd_t) ?Owner {
    if (comptime builtin.os.tag == .linux) {
        const linux = std.os.linux;
        var sx: linux.Statx = undefined;
        const rc = linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .TYPE = true, .MODE = true, .UID = true }, &sx);
        if (linux.errno(rc) != .SUCCESS) return null;
        return .{ .uid = sx.uid, .mode = sx.mode };
    } else if (comptime builtin.os.tag.isDarwin()) {
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return null;
        return .{ .uid = st.uid, .mode = st.mode };
    } else return null; // not `supported`: never trusted
}

fn effectiveUid() u32 {
    if (comptime builtin.os.tag == .linux) return std.os.linux.geteuid();
    if (comptime builtin.os.tag.isDarwin()) return std.c.geteuid();
    return 0;
}

/// Owned by the effective user, of file type `kind`, and not writable by
/// group or others.
fn isTrusted(fd: std.posix.fd_t, kind: u32) bool {
    const o = fdOwner(fd) orelse return false;
    return o.mode & s_ifmt == kind and o.uid == effectiveUid() and o.mode & group_other_write == 0;
}

/// Open one path component under `parent` without following a symlink.
fn openComponent(io: std.Io, parent: std.Io.Dir, name: []const u8, create: bool, iterate: bool) OpenDirError!std.Io.Dir {
    const opts: std.Io.Dir.OpenOptions = .{ .follow_symlinks = false, .iterate = iterate };
    const child = parent.openDir(io, name, opts) catch |err| switch (err) {
        error.FileNotFound => blk: {
            if (!create) return error.NotFound;
            parent.createDir(io, name, dir_permissions) catch |e| switch (e) {
                error.PathAlreadyExists => {},
                else => return error.CacheDirUnavailable,
            };
            break :blk parent.openDir(io, name, opts) catch return error.CacheDirUnavailable;
        },
        error.SymLinkLoop, error.NotDir => {
            const st = parent.statFile(io, name, .{ .follow_symlinks = false }) catch return error.CacheDirUnavailable;
            return if (st.kind == .sym_link) error.InsecureCacheDir else error.CacheDirUnavailable;
        },
        else => return error.CacheDirUnavailable,
    };
    // Linux opens a symlink itself under O_PATH|O_NOFOLLOW; reject anything
    // that is not a real directory.
    const o = fdOwner(child.handle) orelse {
        child.close(io);
        return error.CacheDirUnavailable;
    };
    if (o.mode & s_ifmt != s_ifdir) {
        child.close(io);
        return error.InsecureCacheDir;
    }
    return child;
}

/// Open entry `name` read-only in `dir`, atomically refusing a symlink
/// (`O_NOFOLLOW`) and never blocking (`O_NONBLOCK`), so a FIFO or device
/// planted under an entry name cannot stall `lookup` before `isTrusted`
/// rejects it. Non-blocking is harmless for the regular files kept.
fn openEntry(dir: std.Io.Dir, name: []const u8) ?std.Io.File {
    var path_buf: [entry_name_len + 1]u8 = undefined;
    if (name.len > entry_name_len) return null;
    @memcpy(path_buf[0..name.len], name);
    path_buf[name.len] = 0;
    const path = path_buf[0..name.len :0];
    const fd: std.posix.fd_t = if (comptime builtin.os.tag == .linux) blk: {
        const linux = std.os.linux;
        const rc = linux.openat(dir.handle, path, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .NOCTTY = true, .CLOEXEC = true }, 0);
        if (linux.errno(rc) != .SUCCESS) return null;
        break :blk @intCast(rc);
    } else if (comptime builtin.os.tag.isDarwin()) blk: {
        const rc = std.c.openat(dir.handle, path, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .NOCTTY = true, .CLOEXEC = true });
        if (rc < 0) return null;
        break :blk rc;
    } else return null; // not `supported`: never trusted
    return .{ .handle = fd, .flags = .{ .nonblocking = true } };
}

pub const TrustedDirOptions = struct {
    /// Create missing components with mode 0700.
    create: bool = false,
    /// Open the final directory for iteration (see `clear`).
    iterate: bool = false,
};

/// Open `dir_path` without following symlinks in any component, and require
/// the directory to be owned by the effective user and not
/// group/other-writable. The returned descriptor is the one that was
/// checked; callers must not reopen `dir_path` by name.
pub fn openTrustedDir(io: std.Io, dir_path: []const u8, options: TrustedDirOptions) OpenDirError!std.Io.Dir {
    if (comptime !supported) return error.Unsupported;
    if (dir_path.len == 0) return error.CacheDirUnavailable;
    var it = std.fs.path.componentIterator(dir_path);
    const start: std.Io.Dir.OpenOptions = .{ .iterate = options.iterate and it.peekNext() == null };
    var dir = if (std.fs.path.isAbsolute(dir_path))
        std.Io.Dir.openDirAbsolute(io, "/", start) catch return error.CacheDirUnavailable
    else
        std.Io.Dir.cwd().openDir(io, ".", start) catch return error.CacheDirUnavailable;
    errdefer dir.close(io);
    while (it.next()) |component| {
        const last = it.peekNext() == null;
        const next = try openComponent(io, dir, component.name, options.create, options.iterate and last);
        dir.close(io);
        dir = next;
    }
    if (!isTrusted(dir.handle, s_ifdir)) return error.InsecureCacheDir;
    return dir;
}

/// A cache directory plus the identities mixed into every key.
/// Slices are borrowed and must outlive the `Cache`.
pub const Cache = struct {
    io: std.Io,
    dir_path: []const u8,
    /// Caller identity (e.g. `hostIdentity`).
    identity: []const u8,
    /// Compiler build identity; override only when zamr is built without
    /// its `build.zig` or to model a different compiler build.
    compiler_id: []const u8 = compiler_build_id,

    pub fn key(self: *const Cache, wasm_bytes: []const u8, opts: PrecompileOptions) ?Key {
        return cacheKey(self.compiler_id, self.identity, wasm_bytes, opts);
    }

    /// Returns the verified `.cwasm` payload for `key` (owned by
    /// `allocator`), or null on a miss. Every failure mode — unsupported
    /// platform, untrusted or missing directory, symlinked or non-regular or
    /// untrusted entry, I/O error, OOM, size cap, bad header, key or digest
    /// mismatch, non-`.cwasm` payload — is reported as a miss.
    pub fn lookup(self: *const Cache, allocator: std.mem.Allocator, entry_key: Key) ?[]u8 {
        var name_buf: [entry_name_len]u8 = undefined;
        const name = entryName(entry_key, &name_buf);
        var dir = openTrustedDir(self.io, self.dir_path, .{}) catch return null;
        defer dir.close(self.io);
        const file = openEntry(dir, name) orelse return null;
        defer file.close(self.io);
        if (!isTrusted(file.handle, s_ifreg)) return null;
        const file_len = file.length(self.io) catch return null;
        if (file_len < header_len or file_len - header_len > max_entry_bytes) return null;
        var header: [header_len]u8 = undefined;
        const got_header = file.readPositionalAll(self.io, &header, 0) catch return null;
        if (got_header != header_len) return null;
        const decoded = decodeHeader(&header, entry_key) orelse return null;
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
    pub fn store(self: *const Cache, entry_key: Key, cwasm: []const u8) StoreError!void {
        if (cwasm.len > max_entry_bytes) return error.PayloadTooLarge;
        var dir = openTrustedDir(self.io, self.dir_path, .{ .create = true }) catch |err| return switch (err) {
            error.Unsupported => error.Unsupported,
            error.InsecureCacheDir => error.InsecureCacheDir,
            error.NotFound, error.CacheDirUnavailable => error.CacheDirUnavailable,
        };
        defer dir.close(self.io);

        var name_buf: [entry_name_len]u8 = undefined;
        const name = entryName(entry_key, &name_buf);
        var random: [temp_suffix_hex_len / 2]u8 = undefined;
        self.io.random(&random);
        var temp_buf: [temp_name_len]u8 = undefined;
        @memcpy(temp_buf[0..entry_name_len], name);
        @memcpy(temp_buf[entry_name_len..][0..temp_infix.len], temp_infix);
        @memcpy(temp_buf[entry_name_len + temp_infix.len ..], &std.fmt.bytesToHex(random, .lower));
        const temp_name: []const u8 = &temp_buf;

        // O_CREAT|O_EXCL never follows a symlink at `temp_name`.
        const file = dir.createFile(self.io, temp_name, .{ .exclusive = true, .permissions = file_permissions }) catch
            return error.WriteFailed;
        var file_open = true;
        var published = false;
        defer {
            if (file_open) file.close(self.io);
            if (!published) dir.deleteFile(self.io, temp_name) catch {};
        }
        const header = encodeHeader(entry_key, cwasm);
        file.writePositionalAll(self.io, &header, 0) catch return error.WriteFailed;
        file.writePositionalAll(self.io, cwasm, header_len) catch return error.WriteFailed;
        file.close(self.io);
        file_open = false;
        // rename(2) replaces whatever is at `name` (even a symlink) without
        // following it.
        dir.rename(temp_name, dir, name, self.io) catch return error.RenameFailed;
        published = true;
    }
};

/// Delete every cache-owned file (see `isCacheFileName`) in `dir_path`.
/// A missing directory is an empty cache. The directory must pass the same
/// trust checks as `lookup`/`store` (no symlinked component, owned by the
/// effective user, not group/other-writable) and is iterated through the
/// checked descriptor, so a symlink can never redirect deletion elsewhere.
/// Other files and subdirectories are left untouched.
pub fn clear(io: std.Io, dir_path: []const u8) ClearError!ClearResult {
    var dir = openTrustedDir(io, dir_path, .{ .iterate = true }) catch |err| switch (err) {
        error.NotFound => return .{},
        error.Unsupported => return error.Unsupported,
        error.InsecureCacheDir => return error.InsecureCacheDir,
        error.CacheDirUnavailable => return error.CacheDirUnavailable,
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
    /// A cache was supplied but `opts` are not cacheable, the compiler build
    /// identity is unknown, or the platform is not `supported`.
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
    const entry_key = (if (comptime supported) c.key(wasm_bytes, opts) else null) orelse return .{
        .cwasm = try aot_compile.compileCoreWasm(allocator, wasm_bytes, opts),
        .outcome = .bypassed,
    };
    if (c.lookup(allocator, entry_key)) |cwasm| return .{ .cwasm = cwasm, .outcome = .hit };
    const cwasm = try aot_compile.compileCoreWasm(allocator, wasm_bytes, opts);
    c.store(entry_key, cwasm) catch |err| return .{ .cwasm = cwasm, .outcome = .store_failed, .store_error = err };
    return .{ .cwasm = cwasm, .outcome = .stored };
}
