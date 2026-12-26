const std = @import("std");
const wamr = @import("wamr");
const run_input = @import("run_input.zig");

pub const Loaded = struct {
    input: ?run_input.Input,
    manifest: ?wamr.component_aot.LoadedManifest,
    manifest_path: []u8,

    pub fn deinit(self: *Loaded, allocator: std.mem.Allocator) void {
        if (self.manifest) |*manifest| manifest.deinit();
        if (self.input) |*input| input.deinit(allocator);
        allocator.free(self.manifest_path);
        self.* = undefined;
    }

    pub fn takeInput(self: *Loaded) run_input.Input {
        const input = self.input.?;
        self.input = null;
        return input;
    }

    pub fn takeManifest(self: *Loaded) wamr.component_aot.LoadedManifest {
        const manifest = self.manifest.?;
        self.manifest = null;
        return manifest;
    }
};

pub const Failure = struct {
    err: wamr.component_aot.LoadError,
    manifest_path: []u8,
    explicit: bool,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *Failure) void {
        self.allocator.free(self.manifest_path);
        self.* = undefined;
    }
};

/// Map a component manifest load error to a short user-facing diagnostic.
pub fn errorMessage(err: wamr.component_aot.LoadError) []const u8 {
    return switch (err) {
        error.ManifestNotFound => "manifest sidecar not found at the given path",
        error.ManifestParseFailed => "manifest sidecar could not be parsed",
        error.ManifestVersionMismatch => "manifest format version not understood by this build",
        error.ManifestBuildIdMismatch => "manifest was produced by a different wamr build (recompile with `wamrc compile-component`)",
        error.ManifestComponentMismatch => "manifest's component hash does not match this component (stale — recompile with `wamrc compile-component`)",
        error.ComponentReadFailed => "component file could not be read",
        error.ComponentChanged => "component file changed while it was read",
        error.ManifestCoreMismatch => "manifest references a core module that does not appear in this component (stale — recompile with `wamrc compile-component`)",
        error.ComponentParseFailed => "manifest is valid but the component bytes failed to re-parse for nested-core resolution",
        error.CwasmReadFailed => "could not read a .cwasm artifact referenced from the manifest",
        error.CwasmHashMismatch => "a .cwasm artifact's contents differ from the manifest's recorded hash (tampered or partial write)",
        error.CwasmHashInvalid => "a .cwasm artifact hash is not exactly 64 hexadecimal digits",
        error.OutOfMemory => "out of memory while loading the manifest",
    };
}

pub fn printFailure(failure: Failure, component_path: []const u8) u8 {
    switch (failure.err) {
        error.ComponentChanged => {
            std.debug.print("Error: '{s}' changed while it was read\n", .{component_path});
            return 1;
        },
        error.ComponentReadFailed => {
            std.debug.print("Error: cannot read '{s}': error.ReadFailed\n", .{component_path});
            return 1;
        },
        else => {},
    }
    if (failure.explicit) {
        std.debug.print(
            "Error: --precompiled-manifest '{s}': {s}\n",
            .{ failure.manifest_path, errorMessage(failure.err) },
        );
    } else {
        std.debug.print(
            "Error: AOT manifest at '{s}' is stale or invalid: {s}.\n" ++
                "  Rebuild it with `wamrc compile-component {s}` or run `wamrc run {s}`.\n",
            .{ failure.manifest_path, errorMessage(failure.err), component_path, component_path },
        );
    }
    return 2;
}

pub fn finalize(verb: []const u8, manifest_path: ?[]const u8, core_count: usize) u8 {
    if (core_count == 0) {
        std.debug.print(
            "Error: component has no AOT-compiled cores and `wamr {s}` is AOT-only.\n" ++
                "  See issue #644.\n",
            .{verb},
        );
        return 2;
    }
    if (manifest_path) |path| {
        if (wamr.component_core_backend.debugAotEnabled())
            std.debug.print(
                "wamr: loaded AOT manifest from {s} ({d} core{s} precompiled)\n",
                .{ path, core_count, if (core_count == 1) @as([]const u8, "") else "s" },
            );
    }
    return 0;
}

pub const Result = union(enum) {
    none,
    loaded: Loaded,
    failed: Failure,

    pub fn deinit(self: *Result, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .none => {},
            .loaded => |*loaded| loaded.deinit(allocator),
            .failed => |*failed| failed.deinit(),
        }
        self.* = undefined;
    }
};

pub fn open(
    io: std.Io,
    dir: std.Io.Dir,
    allocator: std.mem.Allocator,
    component_path: []const u8,
    explicit_manifest: ?[]const u8,
    pending_component: ?run_input.PendingComponent,
) !Result {
    var supplied_pending = pending_component;
    defer if (supplied_pending) |*pending| pending.deinit();
    const manifest_path = if (explicit_manifest) |path|
        try allocator.dupe(u8, path)
    else
        try wamr.component_aot.defaultManifestPathFor(allocator, component_path);
    errdefer allocator.free(manifest_path);

    if (explicit_manifest == null) {
        var manifest_file = dir.openFile(io, manifest_path, .{}) catch {
            allocator.free(manifest_path);
            return .none;
        };
        manifest_file.close(io);
    }
    var pending = if (supplied_pending) |value| blk: {
        supplied_pending = null;
        break :blk value;
    } else (try run_input.openPendingComponent(io, dir, component_path)) orelse {
        allocator.free(manifest_path);
        return .none;
    };
    defer pending.deinit();

    var bytes = try run_input.Bytes.init(allocator, @intCast(pending.stat.size));
    errdefer bytes.deinit(allocator);
    const manifest = wamr.component_aot.loadManifestFromOpenComponent(
        allocator,
        manifest_path,
        bytes.data,
        .{
            .io = io,
            .file = pending.file,
            .initial_stat = pending.stat,
        },
    ) catch |err| {
        bytes.deinit(allocator);
        return .{ .failed = .{
            .err = err,
            .manifest_path = manifest_path,
            .explicit = explicit_manifest != null,
            .allocator = allocator,
        } };
    };
    return .{ .loaded = .{
        .input = .{ .bytes = bytes },
        .manifest = manifest,
        .manifest_path = manifest_path,
    } };
}
