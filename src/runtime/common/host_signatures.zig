//! The types of the functions that the runtime itself provides: WASI Preview 1
//! and the `spectest` functions of the specification test suite.
//!
//! Host functions read their arguments without looking at the type that a module
//! declared for the import. Every path that binds one (compiled code, the
//! interpreter, the C API) therefore asks `check` first.

const std = @import("std");
const ValType = @import("types.zig").ValType;
const guestText = @import("guest_text.zig").guestText;

/// An `i32` argument after the eighth, which arm64 passes on the stack.
/// Generated code gives each such argument eight bytes, as the standard ABI
/// does, but Apple's gives an `i32` only four.
pub const StackI32 = packed struct(u64) { value: u32, unused: u32 };

pub const Signature = struct {
    params: []const ValType,
    results: []const ValType,

    /// The signature of a native function whose first parameter is its context.
    /// The others, and the return value, are passed as they are.
    pub fn of(comptime Function: type) Signature {
        const info = @typeInfo(Function).@"fn";
        const params = comptime blk: {
            var list: [info.param_types.len - 1]ValType = undefined;
            for (info.param_types[1..], &list, 1..) |T, *out, i| {
                if (i >= 8 and @sizeOf(T.?) < 8) @compileError("use StackI32 for an i32 after the eighth argument");
                out.* = valType(T.?);
            }
            break :blk list;
        };
        return .{
            .params = &params,
            .results = if (info.return_type.? == void) &.{} else comptime &.{valType(info.return_type.?)},
        };
    }

    /// `func_type` is any type with these two fields, such as `FuncType`.
    pub fn eql(self: Signature, func_type: anytype) bool {
        return std.mem.eql(ValType, self.params, func_type.params) and std.mem.eql(ValType, self.results, func_type.results);
    }

    fn valType(comptime T: type) ValType {
        return switch (T) {
            i32, u32, StackI32 => .i32,
            i64, u64 => .i64,
            f32 => .f32,
            f64 => .f64,
            else => @compileError("no core type for " ++ @typeName(T)),
        };
    }
};

fn returnsErrno(comptime params: []const ValType) Signature {
    return .{ .params = params, .results = &.{.i32} };
}

/// `wasi_snapshot_preview1` and `wasi_unstable`, whose functions have the same
/// core types, and `wasi::thread-spawn`.
pub const wasi = std.StaticStringMap(Signature).initComptime(.{
    .{ "args_get", returnsErrno(&.{ .i32, .i32 }) },
    .{ "args_sizes_get", returnsErrno(&.{ .i32, .i32 }) },
    .{ "clock_res_get", returnsErrno(&.{ .i32, .i32 }) },
    .{ "clock_time_get", returnsErrno(&.{ .i32, .i64, .i32 }) },
    .{ "environ_get", returnsErrno(&.{ .i32, .i32 }) },
    .{ "environ_sizes_get", returnsErrno(&.{ .i32, .i32 }) },
    .{ "fd_advise", returnsErrno(&.{ .i32, .i64, .i64, .i32 }) },
    .{ "fd_allocate", returnsErrno(&.{ .i32, .i64, .i64 }) },
    .{ "fd_close", returnsErrno(&.{.i32}) },
    .{ "fd_datasync", returnsErrno(&.{.i32}) },
    .{ "fd_fdstat_get", returnsErrno(&.{ .i32, .i32 }) },
    .{ "fd_fdstat_set_flags", returnsErrno(&.{ .i32, .i32 }) },
    .{ "fd_fdstat_set_rights", returnsErrno(&.{ .i32, .i64, .i64 }) },
    .{ "fd_filestat_get", returnsErrno(&.{ .i32, .i32 }) },
    .{ "fd_filestat_set_size", returnsErrno(&.{ .i32, .i64 }) },
    .{ "fd_filestat_set_times", returnsErrno(&.{ .i32, .i64, .i64, .i32 }) },
    .{ "fd_pread", returnsErrno(&.{ .i32, .i32, .i32, .i64, .i32 }) },
    .{ "fd_prestat_dir_name", returnsErrno(&.{ .i32, .i32, .i32 }) },
    .{ "fd_prestat_get", returnsErrno(&.{ .i32, .i32 }) },
    .{ "fd_pwrite", returnsErrno(&.{ .i32, .i32, .i32, .i64, .i32 }) },
    .{ "fd_read", returnsErrno(&.{ .i32, .i32, .i32, .i32 }) },
    .{ "fd_readdir", returnsErrno(&.{ .i32, .i32, .i32, .i64, .i32 }) },
    .{ "fd_renumber", returnsErrno(&.{ .i32, .i32 }) },
    .{ "fd_seek", returnsErrno(&.{ .i32, .i64, .i32, .i32 }) },
    .{ "fd_sync", returnsErrno(&.{.i32}) },
    .{ "fd_tell", returnsErrno(&.{ .i32, .i32 }) },
    .{ "fd_write", returnsErrno(&.{ .i32, .i32, .i32, .i32 }) },
    .{ "path_create_directory", returnsErrno(&.{ .i32, .i32, .i32 }) },
    .{ "path_filestat_get", returnsErrno(&.{ .i32, .i32, .i32, .i32, .i32 }) },
    .{ "path_filestat_set_times", returnsErrno(&.{ .i32, .i32, .i32, .i32, .i64, .i64, .i32 }) },
    .{ "path_link", returnsErrno(&.{ .i32, .i32, .i32, .i32, .i32, .i32, .i32 }) },
    .{ "path_open", returnsErrno(&.{ .i32, .i32, .i32, .i32, .i32, .i64, .i64, .i32, .i32 }) },
    .{ "path_readlink", returnsErrno(&.{ .i32, .i32, .i32, .i32, .i32, .i32 }) },
    .{ "path_remove_directory", returnsErrno(&.{ .i32, .i32, .i32 }) },
    .{ "path_rename", returnsErrno(&.{ .i32, .i32, .i32, .i32, .i32, .i32 }) },
    .{ "path_symlink", returnsErrno(&.{ .i32, .i32, .i32, .i32, .i32 }) },
    .{ "path_unlink_file", returnsErrno(&.{ .i32, .i32, .i32 }) },
    .{ "poll_oneoff", returnsErrno(&.{ .i32, .i32, .i32, .i32 }) },
    .{ "proc_exit", Signature{ .params = &.{.i32}, .results = &.{} } },
    .{ "proc_raise", returnsErrno(&.{.i32}) },
    .{ "random_get", returnsErrno(&.{ .i32, .i32 }) },
    .{ "sched_yield", returnsErrno(&.{}) },
    .{ "sock_accept", returnsErrno(&.{ .i32, .i32, .i32 }) },
    .{ "sock_recv", returnsErrno(&.{ .i32, .i32, .i32, .i32, .i32, .i32 }) },
    .{ "sock_send", returnsErrno(&.{ .i32, .i32, .i32, .i32, .i32 }) },
    .{ "sock_shutdown", returnsErrno(&.{ .i32, .i32 }) },
    .{ "thread-spawn", returnsErrno(&.{.i32}) },
});

pub const spectest = std.StaticStringMap(Signature).initComptime(.{
    .{ "print", Signature{ .params = &.{}, .results = &.{} } },
    .{ "print_i32", Signature{ .params = &.{.i32}, .results = &.{} } },
    .{ "print_i64", Signature{ .params = &.{.i64}, .results = &.{} } },
    .{ "print_f32", Signature{ .params = &.{.f32}, .results = &.{} } },
    .{ "print_f64", Signature{ .params = &.{.f64}, .results = &.{} } },
    .{ "print_i32_f32", Signature{ .params = &.{ .i32, .f32 }, .results = &.{} } },
    .{ "print_f64_f64", Signature{ .params = &.{ .f64, .f64 }, .results = &.{} } },
});

pub fn isWasiModule(module_name: []const u8) bool {
    return std.mem.eql(u8, module_name, "wasi_snapshot_preview1") or
        std.mem.eql(u8, module_name, "wasi_unstable") or
        std.mem.eql(u8, module_name, "wasi");
}

pub fn isSpectestModule(module_name: []const u8) bool {
    return std.mem.eql(u8, module_name, "spectest");
}

pub const ImportError = error{ UnknownImport, IncompatibleImportType };

/// An import that nothing was linked to, and why. Format with `{f}`.
pub const UnresolvedImport = struct {
    module_name: []const u8,
    field_name: []const u8,
    reason: ImportError,

    /// `import` is an import description of a module.
    pub fn of(import: anytype, reason: ImportError) UnresolvedImport {
        return .{ .module_name = import.module_name, .field_name = import.field_name, .reason = reason };
    }

    pub fn format(self: UnresolvedImport, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("import `{f}::{f}` {s}", .{ guestText(self.module_name), guestText(self.field_name), switch (self.reason) {
            error.UnknownImport => "is not defined",
            error.IncompatibleImportType => "has an incompatible type",
        } });
    }
};

/// Whether the runtime provides this function with this type.
pub fn check(module_name: []const u8, field_name: []const u8, func_type: anytype) ImportError!void {
    const known = if (isWasiModule(module_name))
        wasi.get(field_name)
    else if (isSpectestModule(module_name))
        spectest.get(field_name)
    else
        null;
    const signature = known orelse return error.UnknownImport;
    if (!signature.eql(func_type)) return error.IncompatibleImportType;
}

test "check: every change of a single position is refused" {
    const testing = std.testing;
    for ([_][]const u8{ "wasi_snapshot_preview1", "spectest" }, [_]std.StaticStringMap(Signature){ wasi, spectest }) |module_name, table| {
        for (table.keys(), table.values()) |name, signature| {
            errdefer std.debug.print("{s}.{s}\n", .{ module_name, name });
            try check(module_name, name, signature);

            var params: [16]ValType = undefined;
            const count = signature.params.len;
            @memcpy(params[0..count], signature.params);
            for (0..count) |i| {
                for ([_]ValType{ .i32, .i64, .f32, .f64, .v128, .funcref, .externref }) |changed| {
                    if (changed == signature.params[i]) continue;
                    params[i] = changed;
                    try testing.expectError(error.IncompatibleImportType, check(module_name, name, Signature{ .params = params[0..count], .results = signature.results }));
                }
                params[i] = signature.params[i];
            }
            params[count] = .i32;
            try testing.expectError(error.IncompatibleImportType, check(module_name, name, Signature{ .params = params[0 .. count + 1], .results = signature.results }));
            if (count > 0) try testing.expectError(error.IncompatibleImportType, check(module_name, name, Signature{ .params = params[0 .. count - 1], .results = signature.results }));

            for ([_][]const ValType{ &.{}, &.{.i32}, &.{.i64}, &.{.f32}, &.{ .i32, .i32 } }) |results| {
                if (std.mem.eql(ValType, results, signature.results)) continue;
                try testing.expectError(error.IncompatibleImportType, check(module_name, name, Signature{ .params = signature.params, .results = results }));
            }
        }
    }
    const yield: Signature = .{ .params = &.{}, .results = &.{.i32} };
    try check("wasi_unstable", "sched_yield", yield);
    try testing.expectError(error.UnknownImport, check("wasi_snapshot_preview1", "nonexistent", yield));
    try testing.expectError(error.UnknownImport, check("spectest", "print_other", Signature{ .params = &.{}, .results = &.{} }));
    try testing.expectError(error.UnknownImport, check("env", "sched_yield", yield));
}
