//! Component-level AOT precompilation (#625 phase 2).
//!
//! Walks every embedded core module in a parsed `Component` and AOT-
//! compiles it via the existing `src/compiler` pipeline, writing each
//! result next to the source `.wasm` as `<stem>.<idx>.cwasm`, with a
//! versioned `<stem>.cwasm.json` manifest sidecar. The manifest
//! records the component's sha256 and the wamr build id so a stale
//! or wrong-component artifact is rejected on load.
//!
//! Mirrors `wasmtime::Engine::precompile_component`. The on-disk
//! layout for `foo.wasm` is:
//!
//! ```text
//! foo.wasm            (source component)
//! foo.cwasm.json      (manifest sidecar)
//! foo.0.cwasm         (per-core AOT artifacts)
//! foo.1.cwasm
//! …
//! ```
//!
//! `loadManifest` is the inverse: parse `<stem>.cwasm.json`, load
//! each referenced `.cwasm` into shared metadata and anonymous code, and return
//! a `LoadedManifest` whose `precompiledCores()` hands the slice
//! directly to `instance.instantiateWithOptions`.
//!
//! Out of scope (per issue #625):
//!   * Cross-process code sharing — every process owns anonymous code pages.
//!   * Cache invalidation beyond build-id + content-hash comparison.

const std = @import("std");
const ctypes = @import("types.zig");
const component_loader = @import("loader.zig");
const core_backend = @import("core_backend.zig");
const aot_file_loader = @import("../runtime/aot/file_loader.zig");
const name_section_mod = @import("../runtime/common/name_section.zig");
const core_types = @import("../runtime/common/types.zig");
const config = @import("../config.zig");
const Sha256 = @import("../shared/sha256.zig").Sha256;
const piece_digest = @import("../shared/piece_digest.zig");

pub const LoadError = error{
    ManifestNotFound,
    ManifestParseFailed,
    ManifestVersionMismatch,
    ManifestBuildIdMismatch,
    ManifestComponentMismatch,
    ComponentReadFailed,
    ComponentChanged,
    /// The manifest's ordered core list does not match the authenticated
    /// component's recursive core walk.
    ManifestCoreMismatch,
    /// v2 loader couldn't re-parse `expected_component_bytes` to
    /// walk its nested-component tree.
    ComponentParseFailed,
    CwasmReadFailed,
    CwasmHashMismatch,
    CwasmHashInvalid,
    OutOfMemory,
};

/// Convention for the default manifest sidecar path next to a
/// component file: strip a trailing `.wasm` (if present) and append
/// `.cwasm.json`. Used both by `wamrc compile-component` (default
/// `-o`) and by `wamr run`'s auto-detect probe — they must stay in
/// sync (issue #645). Caller owns the returned slice.
pub fn defaultManifestPathFor(allocator: std.mem.Allocator, in_path: []const u8) ![]u8 {
    const stem = if (std.mem.endsWith(u8, in_path, ".wasm"))
        in_path[0 .. in_path.len - ".wasm".len]
    else
        in_path;
    return std.mem.concat(allocator, u8, &.{ stem, ".cwasm.json" });
}

/// Manifest schema version. Bump when the on-disk layout or
/// serialization changes in a way that older loaders cannot read.
///
/// v4 uses the authenticated component's recursive core-walk order and
/// piece-list digests. Manifests of other versions are refused; make them again.
pub const manifest_format_version: u32 = 4;

/// Per-core entry in the manifest.
pub const ManifestModuleEntry = struct {
    /// Ordinal in the depth-first recursive core walk used by both compiler
    /// and loader.
    idx: u32,
    /// Relative path under the manifest's directory (e.g. `module3.cwasm`).
    path: []const u8,
    /// Hex digest over the ordered list of 1 MiB piece digests. This is the
    /// integrity value checked by the runtime.
    digest: []const u8 = "",
    /// Plain SHA-256 of the complete `.cwasm`, for tools and people.
    sha256: []const u8 = "",
    /// Plain SHA-256 of the core Wasm module compiled into this `.cwasm`.
    core_sha256: []const u8 = "",
};

/// Top-level manifest. Serialized to / parsed from `<stem>.cwasm.json`.
pub const Manifest = struct {
    /// `manifest_format_version` at write time. Refused on load when
    /// it doesn't match the current loader's expected value.
    version: u32 = manifest_format_version,
    /// wamr build id (`config.version`) at precompile time. Refused
    /// on load when the runtime's build id is different — AOT codegen
    /// is not stable across wamr versions.
    wamr_build_id: []const u8,
    /// Hex digest over the ordered list of 1 MiB piece digests. This is the
    /// integrity value checked by the runtime.
    component_digest: []const u8 = "",
    /// Plain SHA-256 of the original component binary, for tools and people.
    component_sha256: []const u8 = "",
    modules: []const ManifestModuleEntry,
};

/// The result of `loadManifest`: parsed manifest + shared loaded cores owned by
/// the `LoadedManifest`. Callers turn it into the form
/// `instance.instantiateWithOptions` consumes via `precompiledCores`.
pub const LoadedManifest = struct {
    manifest: Manifest,
    /// One parsed module and immutable code mapping per manifest entry.
    loaded_modules: []?aot_file_loader.LoadedModule,
    /// Invalid or incompatible artifacts retain the old byte-buffer path so
    /// instantiation reports the same detailed rejection as before.
    fallback_buffers: []?[]u8,
    /// Pre-built slice ready to pass as `Options.precompiled_cores`.
    /// Borrows from `manifest.modules[]` and `loaded_modules`.
    pcs: []const core_backend.PrecompiledCore,
    /// v4 manifests parse the authenticated component once and retain it for
    /// the CLI's subsequent instantiation.
    component: ?ctypes.Component = null,
    allocator: std.mem.Allocator,
    /// Backing storage for `manifest` strings + entries. The JSON
    /// parser allocates into this arena; `deinit` tears it down.
    arena: *std.heap.ArenaAllocator,

    pub fn precompiledCores(self: *const LoadedManifest) []const core_backend.PrecompiledCore {
        return self.pcs;
    }

    pub fn parsedComponent(self: *const LoadedManifest) ?*const ctypes.Component {
        return if (self.component) |*component| component else null;
    }

    pub fn deinit(self: *LoadedManifest) void {
        for (self.loaded_modules) |*maybe_module| if (maybe_module.*) |*module| module.deinit();
        self.allocator.free(self.loaded_modules);
        for (self.fallback_buffers) |maybe_buffer| if (maybe_buffer) |buffer| self.allocator.free(buffer);
        self.allocator.free(self.fallback_buffers);
        self.allocator.free(self.pcs);
        self.arena.deinit();
        self.allocator.destroy(self.arena);
    }
};

fn parseSha256(hex: []const u8) ?[Sha256.digest_length]u8 {
    if (hex.len != Sha256.digest_length * 2) return null;
    var digest: [Sha256.digest_length]u8 = undefined;
    _ = std.fmt.hexToBytes(&digest, hex) catch return null;
    return digest;
}

/// Per-core input descriptor for in-memory embedded AOT resolution
/// (`@embedFile`-backed `.cwasm` slices paired with an embedded
/// component binary).
pub const EmbeddedCoreInput = struct {
    idx: u32 = 0,
    cwasm_bytes: []const u8,
    digest: ?[]const u8 = null,
    sha256: ?[]const u8 = null,
    core_sha256: ?[]const u8 = null,
};

/// In-memory counterpart to `LoadedManifest` for host binaries that
/// embed `.wasm` and `.cwasm` artifacts via `@embedFile` with zero
/// filesystem I/O. `pcs` borrows `cwasm_bytes` from the caller's
/// embedded blobs and `core_wasm` directly from `expected_component_bytes`.
pub const EmbeddedManifest = struct {
    pcs: []const core_backend.PrecompiledCore,
    allocator: std.mem.Allocator,

    pub fn precompiledCores(self: *const EmbeddedManifest) []const core_backend.PrecompiledCore {
        return self.pcs;
    }

    pub fn instantiationOptions(self: *const EmbeddedManifest) core_backend.Options {
        return .{ .precompiled_cores = self.pcs };
    }

    pub fn deinit(self: *EmbeddedManifest) void {
        self.allocator.free(self.pcs);
    }
};

/// Compute the lowercase hex SHA-256 digest of `bytes`.
pub fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    var hex_buf: [64]u8 = undefined;
    const hex_chars = "0123456789abcdef";
    for (digest, 0..) |b, i| {
        hex_buf[i * 2] = hex_chars[b >> 4];
        hex_buf[i * 2 + 1] = hex_chars[b & 0x0f];
    }
    return hex_buf;
}

pub fn manifestDigestHex(allocator: std.mem.Allocator, bytes: []const u8) error{OutOfMemory}![64]u8 {
    const digest = try piece_digest.hashBytes(allocator, bytes);
    return std.fmt.bytesToHex(digest, .lower);
}

fn digestHex(digest: [piece_digest.digest_length]u8) [64]u8 {
    return std.fmt.bytesToHex(digest, .lower);
}

/// Resolve an in-memory list of embedded `.cwasm` cores against an
/// embedded component binary without any filesystem I/O.
///
/// Parses `expected_component_bytes` into a scratch arena, recursively
/// Resolve in-memory `@embedFile` `.cwasm` slices against a parsed
/// `ctypes.Component` without performing any filesystem I/O.
///
/// Walks all `core_modules` across the root component and any nested
/// sub-components, verifies optional integrity digests on each `.cwasm`,
/// and binds each entry's `core_wasm` slice directly into `live`'s
/// `core_modules` so `Options.findPrecompiledEntry` matches by slice
/// identity during `instance.instantiateWithOptions`.
fn resolveEmbeddedCoresForComponentMode(
    allocator: std.mem.Allocator,
    live: *const ctypes.Component,
    cores: []const EmbeddedCoreInput,
    ordered: bool,
) LoadError!EmbeddedManifest {
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();

    const Visit = struct { data: []const u8, local_idx: u32, hex: ?[64]u8, consumed: bool = false };
    var visits: std.ArrayList(Visit) = .empty;
    defer visits.deinit(scratch.allocator());

    const Walker = struct {
        fn walk(
            comp: *const ctypes.Component,
            list: *std.ArrayList(Visit),
            alloc: std.mem.Allocator,
            use_order: bool,
        ) error{OutOfMemory}!void {
            for (comp.core_modules, 0..) |cm, mi| {
                try list.append(alloc, .{
                    .data = cm.data,
                    .local_idx = @intCast(mi),
                    .hex = if (use_order) null else sha256Hex(cm.data),
                });
            }
            for (comp.components) |child| try walk(child, list, alloc, use_order);
        }
    };
    Walker.walk(live, &visits, scratch.allocator(), ordered) catch return error.OutOfMemory;

    const pcs = allocator.alloc(core_backend.PrecompiledCore, cores.len) catch return error.OutOfMemory;
    errdefer allocator.free(pcs);

    if (ordered and visits.items.len != cores.len) return error.ManifestCoreMismatch;
    for (cores, 0..) |mod, i| {
        if (mod.digest) |expected_digest| {
            const actual_digest = try manifestDigestHex(allocator, mod.cwasm_bytes);
            if (!std.mem.eql(u8, &actual_digest, expected_digest)) return error.CwasmHashMismatch;
        } else if (mod.sha256) |expected_sha| {
            const actual_sha = sha256Hex(mod.cwasm_bytes);
            if (!std.mem.eql(u8, &actual_sha, expected_sha)) return error.CwasmHashMismatch;
        }
        if (ordered) {
            if (mod.idx != @as(u32, @intCast(i))) return error.ManifestCoreMismatch;
            const v = visits.items[i];
            pcs[i] = .{
                .module_idx = v.local_idx,
                .cwasm_bytes = mod.cwasm_bytes,
                .core_wasm = v.data,
            };
        } else if (mod.core_sha256) |want| {
            const match = blk: {
                for (visits.items) |*v| {
                    if (!v.consumed and std.mem.eql(u8, &v.hex.?, want)) {
                        v.consumed = true;
                        break :blk v.*;
                    }
                }
                for (visits.items) |v| {
                    if (std.mem.eql(u8, &v.hex.?, want)) break :blk v;
                }
                break :blk null;
            };
            const v = match orelse return error.ManifestCoreMismatch;
            pcs[i] = .{
                .module_idx = v.local_idx,
                .cwasm_bytes = mod.cwasm_bytes,
                .core_wasm = v.data,
            };
        } else {
            if (mod.idx >= live.core_modules.len) return error.ManifestCoreMismatch;
            const cm = live.core_modules[mod.idx];
            pcs[i] = .{
                .module_idx = mod.idx,
                .cwasm_bytes = mod.cwasm_bytes,
                .core_wasm = cm.data,
            };
        }
    }

    return .{
        .pcs = pcs,
        .allocator = allocator,
    };
}

pub fn resolveEmbeddedCoresForComponent(
    allocator: std.mem.Allocator,
    live: *const ctypes.Component,
    cores: []const EmbeddedCoreInput,
) LoadError!EmbeddedManifest {
    return resolveEmbeddedCoresForComponentMode(allocator, live, cores, false);
}

/// Resolve in-memory `@embedFile` `.cwasm` slices against a component
/// binary without performing any filesystem I/O.
///
/// Mirror of the resolution step in `loadManifest`: parses
/// `expected_component_bytes` into a temporary `ctypes.Component`,
/// walks all `core_modules` across the root component and any nested
/// sub-components, verifies optional integrity digests on each `.cwasm`,
/// and binds each entry's `core_wasm` slice directly into
/// `expected_component_bytes` so `Options.findPrecompiledEntry` matches
/// by slice identity during `instance.instantiateWithOptions`.
pub fn resolveEmbeddedCores(
    allocator: std.mem.Allocator,
    expected_component_bytes: []const u8,
    cores: []const EmbeddedCoreInput,
) LoadError!EmbeddedManifest {
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const live = component_loader.load(expected_component_bytes, scratch.allocator()) catch
        return error.ComponentParseFailed;
    return resolveEmbeddedCoresForComponent(allocator, &live, cores);
}

/// Parse and validate an embedded `<stem>.cwasm.json` manifest string
/// and its corresponding `@embedFile` `.cwasm` slices entirely in memory.
pub fn loadEmbeddedManifest(
    allocator: std.mem.Allocator,
    manifest_json: []const u8,
    cwasm_blobs: []const []const u8,
    expected_component_bytes: []const u8,
) LoadError!EmbeddedManifest {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const parsed = std.json.parseFromSliceLeaky(
        Manifest,
        arena.allocator(),
        manifest_json,
        .{ .ignore_unknown_fields = true },
    ) catch return error.ManifestParseFailed;

    if (parsed.version != manifest_format_version)
        return error.ManifestVersionMismatch;
    if (!std.mem.eql(u8, parsed.wamr_build_id, config.version))
        return error.ManifestBuildIdMismatch;

    const expected_comp_digest = try manifestDigestHex(allocator, expected_component_bytes);
    if (!std.mem.eql(u8, &expected_comp_digest, parsed.component_digest))
        return error.ManifestComponentMismatch;

    if (cwasm_blobs.len != parsed.modules.len)
        return error.ManifestCoreMismatch;

    const inputs = arena.allocator().alloc(EmbeddedCoreInput, parsed.modules.len) catch
        return error.OutOfMemory;
    for (parsed.modules, 0..) |mod, i| {
        const blob_digest = try manifestDigestHex(allocator, cwasm_blobs[i]);
        if (!std.mem.eql(u8, &blob_digest, mod.digest)) return error.CwasmHashMismatch;
        inputs[i] = .{
            .idx = mod.idx,
            .cwasm_bytes = cwasm_blobs[i],
            .digest = null,
            .sha256 = null,
            .core_sha256 = null,
        };
    }

    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const live = component_loader.load(expected_component_bytes, scratch.allocator()) catch
        return error.ComponentParseFailed;
    return resolveEmbeddedCoresForComponentMode(allocator, &live, inputs, true);
}

/// Options controlling `precompileComponent`. Today only the target
/// arch is exposed; future options (opt level, dump-ir hooks, …) slot
/// in here without breaking the API.
///
/// Lives in `aot_compile.zig`; aliased here for callers that only
/// hold a `wamr.component_aot` import.
pub const PrecompileOptions = @import("aot_compile.zig").PrecompileOptions;

/// Sniff the first 8 bytes of `data` for the component magic +
/// version pair. Returns `true` for a component, `false` for a core
/// module, `error.InvalidMagic` for anything else.
pub fn isComponent(data: []const u8) error{InvalidMagic}!bool {
    if (data.len < 8) return error.InvalidMagic;
    const magic = std.mem.readInt(u32, data[0..4], .little);
    if (magic != core_types.wasm_magic) return error.InvalidMagic;
    const version = std.mem.readInt(u32, data[4..8], .little);
    if (version == core_types.component_version) return true;
    if (version == core_types.wasm_version) return false;
    return error.InvalidMagic;
}

/// Read + validate a `<stem>.cwasm.json` manifest sidecar and its
/// referenced `.cwasm` artifacts (resolved relative to the manifest
/// file's parent directory), cross-checking the recorded
/// `component_digest` against `expected_component_bytes`.
///
/// The returned `LoadedManifest.precompiledCores()` slice can be
/// handed straight to `instance.instantiateWithOptions`.
pub fn loadManifest(
    allocator: std.mem.Allocator,
    manifest_path: []const u8,
    expected_component_bytes: []const u8,
) LoadError!LoadedManifest {
    return loadManifestWithDigest(allocator, manifest_path, expected_component_bytes, null);
}

pub fn loadManifestWithDigest(
    allocator: std.mem.Allocator,
    manifest_path: []const u8,
    expected_component_bytes: []const u8,
    expected_component_digest: ?[piece_digest.digest_length]u8,
) LoadError!LoadedManifest {
    return loadManifestImpl(
        allocator,
        manifest_path,
        expected_component_bytes,
        expected_component_digest,
        null,
    );
}

pub const OpenComponentFile = struct {
    io: std.Io,
    file: std.Io.File,
    initial_stat: std.Io.File.Stat,
};

pub fn loadManifestFromOpenComponent(
    allocator: std.mem.Allocator,
    manifest_path: []const u8,
    component_bytes: []u8,
    component_file: OpenComponentFile,
) LoadError!LoadedManifest {
    return loadManifestImpl(
        allocator,
        manifest_path,
        component_bytes,
        null,
        component_file,
    );
}

fn loadManifestImpl(
    allocator: std.mem.Allocator,
    manifest_path: []const u8,
    expected_component_bytes: []const u8,
    expected_component_digest: ?[piece_digest.digest_length]u8,
    open_component: ?OpenComponentFile,
) LoadError!LoadedManifest {
    const cwd = std.Io.Dir.cwd();
    const io = std.Io.Threaded.global_single_threaded.io();
    const parent = std.fs.path.dirname(manifest_path) orelse ".";
    const filename = std.fs.path.basename(manifest_path);
    var dir = cwd.openDir(io, parent, .{}) catch return error.ManifestNotFound;
    defer dir.close(io);

    const json_bytes = dir.readFileAlloc(io, filename, allocator, @fromBackingInt(@intCast(4 * 1024 * 1024))) catch
        return error.ManifestNotFound;
    defer allocator.free(json_bytes);

    const arena = allocator.create(std.heap.ArenaAllocator) catch return error.OutOfMemory;
    errdefer allocator.destroy(arena);
    arena.* = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();

    const parsed = std.json.parseFromSliceLeaky(
        Manifest,
        arena.allocator(),
        json_bytes,
        .{ .ignore_unknown_fields = true },
    ) catch return error.ManifestParseFailed;

    if (parsed.version != manifest_format_version)
        return error.ManifestVersionMismatch;
    if (!std.mem.eql(u8, parsed.wamr_build_id, config.version)) return error.ManifestBuildIdMismatch;

    const component_digest = parseSha256(parsed.component_digest) orelse
        return error.ManifestComponentMismatch;
    if (open_component == null) {
        const component_hash = if (expected_component_digest) |digest|
            digestHex(digest)
        else
            manifestDigestHex(allocator, expected_component_bytes) catch return error.OutOfMemory;
        if (!std.mem.eql(u8, &component_hash, parsed.component_digest))
            return error.ManifestComponentMismatch;
    }

    const loaded_modules = allocator.alloc(?aot_file_loader.LoadedModule, parsed.modules.len) catch
        return error.OutOfMemory;
    @memset(loaded_modules, null);
    const fallback_buffers = allocator.alloc(?[]u8, parsed.modules.len) catch {
        allocator.free(loaded_modules);
        return error.OutOfMemory;
    };
    @memset(fallback_buffers, null);
    var loaded: usize = 0;
    errdefer {
        for (loaded_modules[0..loaded]) |*maybe_module| if (maybe_module.*) |*module| module.deinit();
        for (fallback_buffers[0..loaded]) |maybe_buffer| if (maybe_buffer) |buffer| allocator.free(buffer);
        allocator.free(loaded_modules);
        allocator.free(fallback_buffers);
    }

    const batch_entries = allocator.alloc(aot_file_loader.BatchEntry, parsed.modules.len) catch
        return error.OutOfMemory;
    defer allocator.free(batch_entries);
    for (parsed.modules, batch_entries) |mod, *entry| {
        entry.* = .{
            .path = mod.path,
            .expected_digest = parseSha256(mod.digest) orelse return error.CwasmHashInvalid,
        };
    }
    const ParseContext = struct {
        arena: std.mem.Allocator,
        component: ?ctypes.Component = null,
        failed: bool = false,

        fn run(raw: *anyopaque, bytes: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.component = component_loader.load(bytes, self.arena) catch {
                self.failed = true;
                return;
            };
        }
    };
    var parse_context: ParseContext = .{ .arena = arena.allocator() };
    var extra: ?aot_file_loader.BatchExtraFile = if (open_component) |component_file|
        aot_file_loader.BatchExtraFile.init(
            component_file.io,
            component_file.file,
            component_file.initial_stat,
            @constCast(expected_component_bytes),
            component_digest,
            allocator,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.CwasmReadFailed,
        }
    else
        null;
    defer if (extra) |*file| file.deinit();
    if (extra) |*file| {
        file.after_read_context = &parse_context;
        file.after_read = ParseContext.run;
    }
    const FinishComponent = struct {
        fn run(
            file: *aot_file_loader.BatchExtraFile,
            component_file: OpenComponentFile,
            bytes: []const u8,
            expected: [piece_digest.digest_length]u8,
            alloc: std.mem.Allocator,
            parse: *ParseContext,
        ) LoadError!void {
            if (file.failure()) |err| return switch (err) {
                error.FileChanged => error.ComponentChanged,
                else => error.ComponentReadFailed,
            };
            if (file.remaining.load(.acquire) != 0) {
                const actual = piece_digest.readFileInto(
                    alloc,
                    component_file.io,
                    component_file.file,
                    @constCast(bytes),
                    0,
                    8,
                    true,
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.FileChanged => return error.ComponentChanged,
                    else => return error.ComponentReadFailed,
                };
                file.digest = actual.?;
                file.remaining.store(0, .release);
                const final_stat = component_file.file.stat(component_file.io) catch
                    return error.ComponentReadFailed;
                if (final_stat.size != component_file.initial_stat.size or
                    final_stat.mtime.nanoseconds != component_file.initial_stat.mtime.nanoseconds)
                    return error.ComponentChanged;
            }
            if (!std.mem.eql(u8, &file.digest, &expected))
                return error.ManifestComponentMismatch;
            if (parse.component == null and !parse.failed)
                ParseContext.run(parse, bytes);
        }
    };

    const batch = aot_file_loader.loadManyFromDirWithExtra(
        io,
        dir,
        batch_entries,
        allocator,
        8,
        if (extra) |*file| file else null,
    ) catch |err| batch: {
        if (extra) |*file|
            try FinishComponent.run(
                file,
                open_component.?,
                expected_component_bytes,
                component_digest,
                allocator,
                &parse_context,
            );
        break :batch switch (err) {
            error.HashMismatch => return error.CwasmHashMismatch,
            error.OutOfMemory => return error.OutOfMemory,
            error.FileNotFound, error.FileTooLarge, error.FileChanged, error.ReadFailed => return error.CwasmReadFailed,
            else => null,
        };
    };
    if (batch) |modules| {
        defer allocator.free(modules);
        for (modules, 0..) |module, i| {
            loaded_modules[i] = module;
            loaded += 1;
        }
    } else for (parsed.modules, 0..) |mod, i| {
        const digest = batch_entries[i].expected_digest;
        loaded_modules[i] = aot_file_loader.loadFromDir(io, dir, mod.path, allocator, .{
            .expected_digest = digest,
        }) catch |err| switch (err) {
            error.HashMismatch => return error.CwasmHashMismatch,
            error.OutOfMemory => return error.OutOfMemory,
            error.FileNotFound, error.FileTooLarge, error.FileChanged, error.ReadFailed => return error.CwasmReadFailed,
            else => fallback: {
                const bytes = dir.readFileAlloc(io, mod.path, allocator, @fromBackingInt(@intCast(256 * 1024 * 1024))) catch
                    return error.CwasmReadFailed;
                const actual = piece_digest.hashBytes(allocator, bytes) catch {
                    allocator.free(bytes);
                    return error.OutOfMemory;
                };
                if (!std.mem.eql(u8, &actual, &digest)) {
                    allocator.free(bytes);
                    return error.CwasmHashMismatch;
                }
                fallback_buffers[i] = bytes;
                break :fallback null;
            },
        };
        loaded += 1;
    }

    const pcs = allocator.alloc(core_backend.PrecompiledCore, parsed.modules.len) catch return error.OutOfMemory;
    errdefer allocator.free(pcs);

    var loaded_component: ?ctypes.Component = if (open_component != null) blk: {
        try FinishComponent.run(
            &extra.?,
            open_component.?,
            expected_component_bytes,
            component_digest,
            allocator,
            &parse_context,
        );
        if (parse_context.failed) return error.ComponentParseFailed;
        break :blk parse_context.component orelse return error.ComponentParseFailed;
    } else component_loader.load(expected_component_bytes, arena.allocator()) catch
        return error.ComponentParseFailed;
    const live = &loaded_component.?;

    const Visit = struct { data: []const u8, local_idx: u32 };
    var visits: std.ArrayList(Visit) = .empty;
    defer visits.deinit(arena.allocator());
    const Walker = struct {
        fn walk(
            comp: *const ctypes.Component,
            list: *std.ArrayList(Visit),
            alloc: std.mem.Allocator,
        ) error{OutOfMemory}!void {
            for (comp.core_modules, 0..) |cm, mi| {
                try list.append(alloc, .{ .data = cm.data, .local_idx = @intCast(mi) });
            }
            for (comp.components) |child| try walk(child, list, alloc);
        }
    };
    Walker.walk(live, &visits, arena.allocator()) catch return error.OutOfMemory;
    if (visits.items.len != parsed.modules.len) return error.ManifestCoreMismatch;

    for (parsed.modules, 0..) |mod, i| {
        if (mod.idx != @as(u32, @intCast(i))) return error.ManifestCoreMismatch;
        const v = visits.items[i];
        pcs[i] = .{
            .module_idx = v.local_idx,
            .cwasm_bytes = fallback_buffers[i] orelse &.{},
            .loaded_module = if (loaded_modules[i]) |*module| module else null,
            .core_wasm = v.data,
        };
    }

    return .{
        .manifest = parsed,
        .loaded_modules = loaded_modules,
        .fallback_buffers = fallback_buffers,
        .pcs = pcs,
        .component = loaded_component,
        .allocator = allocator,
        .arena = arena,
    };
}

// ─── Tests ──────────────────────────────────────────────────────────────────

test "isComponent: core module vs component" {
    const core = [_]u8{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 };
    const comp = [_]u8{ 0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00 };
    const bad = [_]u8{ 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 };
    try std.testing.expectEqual(false, try isComponent(&core));
    try std.testing.expectEqual(true, try isComponent(&comp));
    try std.testing.expectError(error.InvalidMagic, isComponent(&bad));
    try std.testing.expectError(error.InvalidMagic, isComponent(&.{}));
}

test "defaultManifestPathFor: strips .wasm and appends .cwasm.json (#645)" {
    const alloc = std.testing.allocator;

    const a = try defaultManifestPathFor(alloc, "/tmp/stdio-echo.wasm");
    defer alloc.free(a);
    try std.testing.expectEqualStrings("/tmp/stdio-echo.cwasm.json", a);

    // No .wasm suffix → append directly (preserves the prior fallback).
    const b = try defaultManifestPathFor(alloc, "/tmp/stdio-echo");
    defer alloc.free(b);
    try std.testing.expectEqualStrings("/tmp/stdio-echo.cwasm.json", b);

    // .wasm appears mid-path but not as suffix → don't strip.
    const c = try defaultManifestPathFor(alloc, "/tmp/a.wasm.bak");
    defer alloc.free(c);
    try std.testing.expectEqualStrings("/tmp/a.wasm.bak.cwasm.json", c);
}

const test_core_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x03, 0x02, 0x01, 0x00, 0x05, 0x03, 0x01, 0x00,
    0x01, 0x07, 0x12, 0x02, 0x06, 'm',  'e',  'm',
    'o',  'r',  'y',  0x02, 0x00, 0x05, 'a',  'd',
    'd',  '4',  '2',  0x00, 0x00, 0x0a, 0x09, 0x01,
    0x07, 0x00, 0x20, 0x00, 0x41, 0x2a, 0x6a, 0x0b,
};

fn writeTestLeb(out: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u32) !void {
    var x = v;
    while (true) {
        var b: u8 = @intCast(x & 0x7f);
        x >>= 7;
        if (x != 0) b |= 0x80;
        try out.append(allocator, b);
        if (x == 0) break;
    }
}

fn buildTestMinimalComponent(allocator: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00 });
    try out.append(allocator, 1);
    try writeTestLeb(&out, allocator, @intCast(test_core_wasm.len));
    try out.appendSlice(allocator, &test_core_wasm);

    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(allocator);
    try writeTestLeb(&body, allocator, 1);
    try body.append(allocator, 0x00);
    try writeTestLeb(&body, allocator, 0);
    try writeTestLeb(&body, allocator, 0);

    try out.append(allocator, 2);
    try writeTestLeb(&out, allocator, @intCast(body.items.len));
    try out.appendSlice(allocator, body.items);

    return out.toOwnedSlice(allocator);
}

fn buildTestNestedComponent(allocator: std.mem.Allocator) ![]u8 {
    const sub_bytes = try buildTestMinimalComponent(allocator);
    defer allocator.free(sub_bytes);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00 });
    try out.append(allocator, 4);
    try writeTestLeb(&out, allocator, @intCast(sub_bytes.len));
    try out.appendSlice(allocator, sub_bytes);

    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(allocator);
    try writeTestLeb(&body, allocator, 1);
    try body.append(allocator, 0x00);
    try writeTestLeb(&body, allocator, 0);
    try writeTestLeb(&body, allocator, 0);

    try out.append(allocator, 5);
    try writeTestLeb(&out, allocator, @intCast(body.items.len));
    try out.appendSlice(allocator, body.items);

    return out.toOwnedSlice(allocator);
}

test "resolveEmbeddedCores: resolves top-level and nested cores with zero-copy slice identity" {
    const alloc = std.testing.allocator;
    const comp_bytes = try buildTestMinimalComponent(alloc);
    defer alloc.free(comp_bytes);

    const fake_cwasm = "WAMR_CWASM_PAYLOAD_0";
    const cwasm_sha = sha256Hex(fake_cwasm);
    const core_sha = sha256Hex(&test_core_wasm);

    // 1. Match by core_sha256 + verify cwasm sha256.
    var embedded = try resolveEmbeddedCores(alloc, comp_bytes, &.{
        .{
            .idx = 0,
            .cwasm_bytes = fake_cwasm,
            .sha256 = &cwasm_sha,
            .core_sha256 = &core_sha,
        },
    });
    defer embedded.deinit();

    const pcs = embedded.precompiledCores();
    try std.testing.expectEqual(@as(usize, 1), pcs.len);
    try std.testing.expectEqual(@as(u32, 0), pcs[0].module_idx);
    try std.testing.expectEqual(@intFromPtr(fake_cwasm.ptr), @intFromPtr(pcs[0].cwasm_bytes.ptr));
    try std.testing.expect(pcs[0].core_wasm != null);

    // Parse component_bytes separately as `instantiateWithOptions` caller would,
    // and verify `Options.findPrecompiledEntry` matches by slice identity.
    var parse_arena = std.heap.ArenaAllocator.init(alloc);
    defer parse_arena.deinit();
    const live = try component_loader.load(comp_bytes, parse_arena.allocator());
    const opts = embedded.instantiationOptions();
    const matched = opts.findPrecompiledEntry(live.core_modules[0].data, 0);
    try std.testing.expect(matched != null);
    try std.testing.expectEqualSlices(u8, fake_cwasm, matched.?.cwasm_bytes);

    // 2. Fallback match by idx when core_sha256 is null.
    var fallback = try resolveEmbeddedCores(alloc, comp_bytes, &.{
        .{ .idx = 0, .cwasm_bytes = fake_cwasm },
    });
    defer fallback.deinit();
    try std.testing.expectEqual(@as(usize, 1), fallback.precompiledCores().len);
    try std.testing.expect(fallback.instantiationOptions().findPrecompiledEntry(live.core_modules[0].data, 0) != null);

    // 3. Nested sub-component core resolution via core_sha256.
    const nested_bytes = try buildTestNestedComponent(alloc);
    defer alloc.free(nested_bytes);
    var nested_embedded = try resolveEmbeddedCores(alloc, nested_bytes, &.{
        .{
            .idx = 0,
            .cwasm_bytes = fake_cwasm,
            .sha256 = &cwasm_sha,
            .core_sha256 = &core_sha,
        },
    });
    defer nested_embedded.deinit();
    const nested_live = try component_loader.load(nested_bytes, parse_arena.allocator());
    try std.testing.expectEqual(@as(usize, 0), nested_live.core_modules.len);
    try std.testing.expectEqual(@as(usize, 1), nested_live.components.len);
    const sub_core_data = nested_live.components[0].core_modules[0].data;
    try std.testing.expect(nested_embedded.instantiationOptions().findPrecompiledEntry(sub_core_data, 0) != null);
}

test "resolveEmbeddedCores and loadEmbeddedManifest: reject hash, version, and core mismatches" {
    const alloc = std.testing.allocator;
    const comp_bytes = try buildTestNestedComponent(alloc);
    defer alloc.free(comp_bytes);

    const fake_cwasm = "WAMR_CWASM_NESTED_0";
    const cwasm_sha = sha256Hex(fake_cwasm);
    const core_sha = sha256Hex(&test_core_wasm);
    const manifest_cwasm_digest = try manifestDigestHex(alloc, fake_cwasm);
    const comp_digest = try manifestDigestHex(alloc, comp_bytes);
    const comp_sha = sha256Hex(comp_bytes);
    const bad_sha = "0000000000000000000000000000000000000000000000000000000000000000";

    // Bad cwasm sha256 in resolveEmbeddedCores.
    try std.testing.expectError(
        error.CwasmHashMismatch,
        resolveEmbeddedCores(alloc, comp_bytes, &.{
            .{ .idx = 0, .cwasm_bytes = fake_cwasm, .sha256 = bad_sha, .core_sha256 = &core_sha },
        }),
    );

    // Bad core_sha256 in resolveEmbeddedCores.
    try std.testing.expectError(
        error.ManifestCoreMismatch,
        resolveEmbeddedCores(alloc, comp_bytes, &.{
            .{ .idx = 0, .cwasm_bytes = fake_cwasm, .sha256 = &cwasm_sha, .core_sha256 = bad_sha },
        }),
    );

    // Valid loadEmbeddedManifest round-trip in memory.
    const manifest_json = try std.fmt.allocPrint(
        alloc,
        \\{{
        \\  "version": {d},
        \\  "wamr_build_id": "{s}",
        \\  "component_digest": "{s}",
        \\  "component_sha256": "{s}",
        \\  "modules": [
        \\    {{
        \\      "idx": 0,
        \\      "path": "nested.0.cwasm",
        \\      "digest": "{s}",
        \\      "sha256": "{s}",
        \\      "core_sha256": "{s}"
        \\    }}
        \\  ]
        \\}}
    ,
        .{
            manifest_format_version,
            config.version,
            &comp_digest,
            &comp_sha,
            &manifest_cwasm_digest,
            &cwasm_sha,
            &core_sha,
        },
    );
    defer alloc.free(manifest_json);

    var loaded = try loadEmbeddedManifest(alloc, manifest_json, &.{fake_cwasm}, comp_bytes);
    defer loaded.deinit();
    try std.testing.expectEqual(@as(usize, 1), loaded.precompiledCores().len);

    // Corrupted cwasm blob triggers CwasmHashMismatch.
    try std.testing.expectError(
        error.CwasmHashMismatch,
        loadEmbeddedManifest(alloc, manifest_json, &.{"corrupted"}, comp_bytes),
    );

    // Wrong blob count triggers ManifestCoreMismatch.
    try std.testing.expectError(
        error.ManifestCoreMismatch,
        loadEmbeddedManifest(alloc, manifest_json, &.{}, comp_bytes),
    );

    // Wrong component bytes triggers ManifestComponentMismatch.
    try std.testing.expectError(
        error.ManifestComponentMismatch,
        loadEmbeddedManifest(alloc, manifest_json, &.{fake_cwasm}, "wrong-component"),
    );

    // Invalid component binary in resolveEmbeddedCores triggers ComponentParseFailed.
    try std.testing.expectError(
        error.ComponentParseFailed,
        resolveEmbeddedCores(alloc, "invalid-wasm", &.{}),
    );

    // Out-of-range idx when core_sha256 is null triggers ManifestCoreMismatch.
    try std.testing.expectError(
        error.ManifestCoreMismatch,
        resolveEmbeddedCores(alloc, comp_bytes, &.{
            .{ .idx = 99, .cwasm_bytes = fake_cwasm },
        }),
    );

    // Malformed JSON triggers ManifestParseFailed.
    try std.testing.expectError(
        error.ManifestParseFailed,
        loadEmbeddedManifest(alloc, "{not-json", &.{}, comp_bytes),
    );

    // Unsupported version triggers ManifestVersionMismatch.
    const bad_ver_json = try std.fmt.allocPrint(
        alloc,
        "{{\"version\":99,\"wamr_build_id\":\"{s}\",\"component_digest\":\"{s}\",\"component_sha256\":\"{s}\",\"modules\":[]}}",
        .{ config.version, &comp_digest, &comp_sha },
    );
    defer alloc.free(bad_ver_json);
    try std.testing.expectError(
        error.ManifestVersionMismatch,
        loadEmbeddedManifest(alloc, bad_ver_json, &.{}, comp_bytes),
    );

    // Mismatched build id triggers ManifestBuildIdMismatch.
    const bad_build_json = try std.fmt.allocPrint(
        alloc,
        "{{\"version\":{d},\"wamr_build_id\":\"stale-build\",\"component_digest\":\"{s}\",\"component_sha256\":\"{s}\",\"modules\":[]}}",
        .{ manifest_format_version, &comp_digest, &comp_sha },
    );
    defer alloc.free(bad_build_json);
    try std.testing.expectError(
        error.ManifestBuildIdMismatch,
        loadEmbeddedManifest(alloc, bad_build_json, &.{}, comp_bytes),
    );
}
