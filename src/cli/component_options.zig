const std = @import("std");
const zamr = @import("zamr");
const sandbox = @import("sandbox.zig");

pub const RunOptions = struct {
    fuel: ?u32,
    log_level: ?zamr.wasi_cli_adapter.WasiLogLevel,
    log_format: ?zamr.wasi_cli_adapter.WasiLogFormat,
    config_entries: []zamr.wasi_cli_adapter.ConfigEntry,
};

/// The options, or the exit code after a message about a wrong one.
pub const Validation = union(enum) {
    options: RunOptions,
    exit_code: u8,
};

/// Check the options of `zamr run` for a component before anything is loaded, so that a wrong
/// option is reported before a problem with a file. `arena` owns the strings of the result.
pub fn validate(
    arena: std.mem.Allocator,
    environ_map: *const std.process.Environ.Map,
    invoke: bool,
    log_level: ?zamr.wasi_cli_adapter.WasiLogLevel,
    log_format: ?zamr.wasi_cli_adapter.WasiLogFormat,
    config_path: ?[]const u8,
    sandbox_flags: sandbox.SandboxFlags,
) Validation {
    if (invoke) {
        std.debug.print("error: --invoke is only supported for core WebAssembly modules and .cwasm files, not components\n", .{});
        return .{ .exit_code = 2 };
    }
    const fuel = sandbox_flags.aotFuelBudget() catch {
        std.debug.print("error: --fuel value exceeds AOT/JIT u32 fuel limit (4294967295)\n", .{});
        return .{ .exit_code = 2 };
    };
    // `ZAMR_LOG_LEVEL` is consulted only when `--log-level` was
    // not passed on the command line; the CLI flag wins. Mirrors
    // RUST_LOG / similar conventions. (#583 B5)
    const effective_log_level: ?zamr.wasi_cli_adapter.WasiLogLevel = log_level orelse blk: {
        const raw = environ_map.get("ZAMR_LOG_LEVEL") orelse break :blk null;
        if (raw.len == 0) break :blk null;
        const parsed = zamr.wasi_cli_adapter.WasiLogLevel.fromString(raw) orelse {
            std.debug.print(
                "warning: ZAMR_LOG_LEVEL='{s}' is not one of trace|debug|info|warn|error|critical; ignoring\n",
                .{raw},
            );
            break :blk null;
        };
        break :blk parsed;
    };
    const effective_log_format = resolveLogFormat(log_format, environ_map) catch {
        std.debug.print(
            "error: ZAMR_LOG_FORMAT='{s}' is not one of text|json\n",
            .{environ_map.get("ZAMR_LOG_FORMAT") orelse ""},
        );
        return .{ .exit_code = 1 };
    };
    const config_entries = loadConfigStore(arena, environ_map, config_path) catch |err| {
        std.debug.print("Error: --config-store '{s}': {}\n", .{ config_path orelse "", err });
        return .{ .exit_code = 2 };
    };
    return .{ .options = .{
        .fuel = fuel,
        .log_level = effective_log_level,
        .log_format = effective_log_format,
        .config_entries = config_entries,
    } };
}

/// Assemble the merged `wasi:config/store@0.2.0-rc.1` backing slice
/// from two layered sources (#583 B6):
///
///   1. **Env-var layer** — every host process env var whose name
///      begins with `ZAMR_CONFIG_`. The prefix is stripped and the
///      remainder is **lower-cased ASCII-only** (so
///      `ZAMR_CONFIG_API_KEY=secret` becomes
///      `ConfigEntry{ name = "api_key", value = "secret" }`). The
///      value is taken verbatim. Empty keys (`ZAMR_CONFIG_=`) are
///      skipped.
///   2. **File layer** — if `config_path` is non-null, the JSON file
///      at that path is parsed as a flat `{ "key": "value", ... }`
///      object. Non-string values are rejected with
///      `error.ConfigStoreInvalidValueType`. Nested objects / arrays
///      are also rejected — the wasi:config WIT only models flat
///      `string → string` pairs.
///
/// Precedence: **file overrides env**. Env entries whose lower-cased
/// key matches a file-layer key are dropped before concatenation, so
/// `configStoreGet`'s first-match walk in the adapter returns the
/// file value. The file entries are listed first in the returned
/// slice and the surviving env entries are appended afterwards;
/// `lookupConfig`'s walk semantics preserve the precedence regardless.
///
/// Lifetimes: all string storage is allocated through `arena`. Caller
/// owns the arena and is responsible for tearing it down after the
/// adapter has finished its run.
pub fn loadConfigStore(
    arena: std.mem.Allocator,
    environ_map: *const std.process.Environ.Map,
    config_path: ?[]const u8,
) ![]zamr.wasi_cli_adapter.ConfigEntry {
    const prefix = "ZAMR_CONFIG_";
    var file_entries: std.ArrayListUnmanaged(zamr.wasi_cli_adapter.ConfigEntry) = .empty;
    var file_keys: std.StringHashMapUnmanaged(void) = .empty;
    if (config_path) |path| {
        const cwd = std.Io.Dir.cwd();
        const io = std.Io.Threaded.global_single_threaded.io();
        const bytes = cwd.readFileAlloc(io, path, arena, @fromBackingInt(@intCast(8 * 1024 * 1024))) catch |err| switch (err) {
            error.FileNotFound => return error.ConfigStoreNotFound,
            else => return err,
        };
        var parsed = std.json.parseFromSlice(std.json.Value, arena, bytes, .{}) catch
            return error.ConfigStoreInvalidJson;
        defer parsed.deinit();
        switch (parsed.value) {
            .object => |object| {
                var iterator = object.iterator();
                while (iterator.next()) |entry| {
                    const value = switch (entry.value_ptr.*) {
                        .string => |string| string,
                        else => return error.ConfigStoreInvalidValueType,
                    };
                    const name = try arena.dupe(u8, entry.key_ptr.*);
                    try file_entries.append(arena, .{
                        .name = name,
                        .value = try arena.dupe(u8, value),
                    });
                    try file_keys.put(arena, name, {});
                }
            },
            else => return error.ConfigStoreInvalidRoot,
        }
    }

    var env_entries: std.ArrayListUnmanaged(zamr.wasi_cli_adapter.ConfigEntry) = .empty;
    var iterator = environ_map.array_hash_map.iterator();
    while (iterator.next()) |entry| {
        const name = entry.key_ptr.*;
        if (!std.mem.startsWith(u8, name, prefix)) continue;
        const tail = name[prefix.len..];
        if (tail.len == 0) continue;
        const lowered = try std.ascii.allocLowerString(arena, tail);
        if (file_keys.contains(lowered)) continue;
        try env_entries.append(arena, .{
            .name = lowered,
            .value = try arena.dupe(u8, entry.value_ptr.*),
        });
    }

    var merged: std.ArrayListUnmanaged(zamr.wasi_cli_adapter.ConfigEntry) = .empty;
    try merged.ensureTotalCapacity(arena, file_entries.items.len + env_entries.items.len);
    try merged.appendSlice(arena, file_entries.items);
    try merged.appendSlice(arena, env_entries.items);
    return merged.items;
}

pub fn resolveLogFormat(
    cli_format: ?zamr.wasi_cli_adapter.WasiLogFormat,
    env: *const std.process.Environ.Map,
) error{InvalidLogFormat}!?zamr.wasi_cli_adapter.WasiLogFormat {
    if (cli_format) |format| return format;
    const raw = env.get("ZAMR_LOG_FORMAT") orelse return null;
    if (raw.len == 0) return null;
    return zamr.wasi_cli_adapter.WasiLogFormat.fromName(raw) orelse error.InvalidLogFormat;
}
