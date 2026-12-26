//! Function references keep the core instance that owns their code.

const std = @import("std");
const wamr = @import("wamr");
const aot_harness = @import("aot_harness.zig");
const component_fixture = @import("component_fixture.zig");

const modes = [_]component_fixture.Mode{
    .{ .name = "aot-o0", .options = .{ .optimize = false } },
} ++ component_fixture.all_modes;

const passing = [_][]const u8{
    "owner",
    "importer",
    "reexport",
    "element",
    "get-set",
    "grow",
    "fill",
    "global",
    "mutable-global",
    "call-ref",
    "callback",
    "reverse",
    "multi",
    "multi-reexport",
    "ref-result",
    "tail",
    "tail-restore",
};

test "shared tables and globals call functions with their owning core context" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    for (modes) |mode| {
        errdefer std.debug.print("mode {s}\n", .{mode.name});
        var fixture = try component_fixture.Fixture.init(
            @embedFile("shared_tables_cores"),
            mode,
        );
        defer fixture.deinit();
        for (passing) |name| {
            errdefer std.debug.print("export {s}\n", .{name});
            try std.testing.expectEqual(0, try fixture.call(name));
        }
    }
}

test "shared table nulls, wrong signatures and callee traps end the call" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    for (modes) |mode| {
        inline for (.{ "null", "wrong", "trap" }) |name| {
            errdefer std.debug.print("mode {s}, export {s}\n", .{ mode.name, name });
            var fixture = try component_fixture.Fixture.init(
                @embedFile("shared_tables_cores"),
                mode,
            );
            defer fixture.deinit();
            try std.testing.expect(std.meta.isError(fixture.call(name)));
            try std.testing.expect(std.meta.isError(fixture.call("owner")));
        }
    }
}

fn callCore(entry: wamr.component_instance.ComponentInstance.CoreInstanceEntry, name: []const u8) !i32 {
    if (entry.aot_inst) |inst| {
        var buffer: [1]wamr.aot_runtime.ScalarResult = undefined;
        const results = try wamr.aot_runtime.callFuncScalar(
            inst,
            wamr.aot_runtime.findExportFunc(inst, name).?,
            &.{},
            &.{.i32},
            &.{},
            &buffer,
        );
        return results[0].i32;
    }
    const inst = entry.module_inst.?;
    const env = try wamr.exec_env.ExecEnv.create(inst, 4096, std.testing.allocator);
    defer env.destroy();
    try wamr.interp.executeFunction(env, inst.module.findExport(name, .function).?.index);
    return (try env.pop()).i32;
}

test "references published before a start trap keep the failed core instance alive" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    for (modes) |mode| {
        errdefer std.debug.print("mode {s}\n", .{mode.name});
        var fixture = try component_fixture.Fixture.load(
            @embedFile("shared_tables_failed_start"),
            mode,
        );
        defer fixture.deinit();
        try std.testing.expectError(
            error.StartFunctionFailed,
            fixture.inst.linkImports(.empty),
        );
        const owner = fixture.inst.core_instances[0];
        const failed = fixture.inst.core_instances[2];
        if (failed.aot_inst) |failed_aot| {
            try std.testing.expect(owner.aot_inst != null);
            const element = owner.aot_inst.?.tables[0].getElement(0);
            try std.testing.expect(element != null);
            try std.testing.expectEqual(
                @as(?*anyopaque, @ptrCast(failed_aot)),
                element.?.aot_inst,
            );
            try std.testing.expectEqual(
                @as(?*anyopaque, @ptrCast(failed_aot)),
                owner.aot_inst.?.globals[0].source_aot,
            );
        } else {
            try std.testing.expect(owner.module_inst != null);
            const element = owner.module_inst.?.tables[0].getElement(0);
            try std.testing.expect(element != null);
            try std.testing.expectEqual(
                failed.module_inst,
                element.?.module_inst,
            );
            try std.testing.expectEqual(
                failed.module_inst,
                owner.module_inst.?.globals[0].source_module,
            );
        }
        const consumer = fixture.inst.core_instances[4];
        try std.testing.expectEqual(@as(i32, 21), try callCore(consumer, "indirect"));
    }
}

test "references published before a later creation failure keep the AOT instance alive" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    for (modes[0..1]) |mode| {
        var fixture = try component_fixture.Fixture.loadAllowAotFallback(
            @embedFile("shared_tables_failed_segments"),
            mode,
        );
        defer fixture.deinit();
        try fixture.inst.linkImports(.empty);
        try std.testing.expectEqual(@as(usize, 1), fixture.inst.failed_core_instances.items.len);
        const failed = fixture.inst.failed_core_instances.items[0].aot_inst.?;
        const owner = fixture.inst.core_instances[0].aot_inst.?;
        const element = owner.tables[0].getElement(1).?;
        try std.testing.expectEqual(@as(?*anyopaque, @ptrCast(failed)), element.aot_inst);
        try std.testing.expectEqual(@as(i32, 21), try callCore(fixture.inst.core_instances[4], "indirect"));
    }
}

test "imported immutable funcref globals retain the exporting core instance" {
    const mode: component_fixture.Mode = .{ .name = "interpreter", .options = null };
    var fixture = try component_fixture.Fixture.init(
        @embedFile("shared_tables_immutable_global"),
        mode,
    );
    defer fixture.deinit();
    inline for (.{ "import", "own", "exported", "table", "reimported" }) |name| {
        errdefer std.debug.print("export {s}\n", .{name});
        try std.testing.expectEqual(@as(u32, 5), try fixture.call(name));
    }
}

test "compiled immutable funcref globals retain the exporting core instance" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    for (modes) |mode| {
        errdefer std.debug.print("mode {s}\n", .{mode.name});
        var fixture = try component_fixture.Fixture.init(
            @embedFile("shared_tables_immutable_global_aot"),
            mode,
        );
        defer fixture.deinit();
        inline for (.{ "direct", "table", "reimported" }) |name| {
            errdefer std.debug.print("export {s}\n", .{name});
            try std.testing.expectEqual(@as(u32, 105), try fixture.call(name));
        }
    }
}

test "two instances of one precompiled core retain distinct function owners" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    for (modes) |mode| {
        // Reusing one lazy sidecar for repeated instances is covered by the
        // separate lazy-JIT table/sidecar change.
        if (std.mem.eql(u8, mode.name, "lazy")) continue;
        errdefer std.debug.print("mode {s}\n", .{mode.name});
        var fixture = try component_fixture.Fixture.init(
            @embedFile("shared_tables_repeated_core"),
            mode,
        );
        defer fixture.deinit();
        try std.testing.expectEqual(@as(u32, 0), try fixture.call("check"));
    }
}

const Late = struct { wasm: []const u8, exports: []const []const u8, expected: u32 = 10 };

/// An owner that stores its functions after another instance made its table or global shared.
const late = [_]Late{
    .{ .wasm = @embedFile("shared_tables_late_table"), .exports = &.{"after-set"} },
    .{ .wasm = @embedFile("shared_tables_late_table_ops"), .exports = &.{ "after-set", "after-fill", "after-init", "after-grow", "after-get" } },
    .{ .wasm = @embedFile("shared_tables_reexported_table"), .exports = &.{"after-set"} },
    .{ .wasm = @embedFile("shared_tables_late_global"), .exports = &.{ "from-start", "from-private-global", "from-private-table" } },
    // With the caller's context, the callee would write past the caller's globals.
    .{ .wasm = @embedFile("shared_tables_globals_overrun"), .exports = &.{"after-set"}, .expected = 7 },
};

test "functions stored after a table or global became shared enter their owner" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    for (modes) |mode| {
        for (late) |case| {
            var fixture = try component_fixture.Fixture.init(case.wasm, mode);
            defer fixture.deinit();
            for (case.exports) |name| {
                errdefer std.debug.print("mode {s}, export {s}\n", .{ mode.name, name });
                try std.testing.expectEqual(case.expected, try fixture.call(name));
            }
        }
    }
}
