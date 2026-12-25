//! Calls of function imports that nothing was linked to.
//!
//! `wamr run` refuses such a module, but an embedder or a component may run it.
//! However the call is made, it must then end with a trap: compiled code used to
//! jump to address 0, and the interpreter used to return zeros.
//!
//! Part of the `trap_order_test.zig` binary.

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");
const wabt = @import("wabt");
const aot_harness = @import("aot_harness.zig");

const aot_runtime = wamr.aot_runtime;
const Value = wamr.types.Value;
const allocator = std.testing.allocator;

const calls = [_][]const u8{
    "direct",     "tail",            "table",      "table after ref.func",      "tail table",
    "call_ref",   "return_call_ref", "other type", "other type after ref.func", "loop",
    "table loop",
};

/// Every function in `calls` sets the global to 1 and then calls an import. The
/// import `other` has more parameters than there are registers.
const test_module =
    \\(module
    \\  (type $t (func (param i32) (result i32)))
    \\  (type $other (func (param i64 f64 v128 i32 i32 i32 i32 i32 i32 i32) (result i64 f32)))
    \\  (import "env" "other" (func $other (type $other)))
    \\  (import "env" "same" (func $same (type $t)))
    \\  (import "env" "missing" (func $missing (type $t)))
    \\  (memory 1)
    \\  (table 2 funcref)
    \\  (elem (i32.const 0) $missing)
    \\  (elem declare func $missing $other)
    \\  (global $g (mut i32) (i32.const 0))
    \\  (export "again" (func $missing))
    \\  (func (export "progress") (result i32) (global.get $g))
    \\  (func (export "reference") (result funcref) (ref.func $missing))
    \\  (func (export "direct") (param i32) (result i32)
    \\    (global.set $g (i32.const 1))
    \\    (drop (call $missing (local.get 0)))
    \\    (global.set $g (i32.const 2))
    \\    (i32.const 5))
    \\  (func (export "tail") (param i32) (result i32)
    \\    (global.set $g (i32.const 1))
    \\    (return_call $missing (local.get 0)))
    \\  (func (export "table") (param i32) (result i32)
    \\    (global.set $g (i32.const 1))
    \\    (call_indirect (type $t) (local.get 0) (i32.const 0)))
    \\  (func (export "table after ref.func") (param i32) (result i32)
    \\    (table.set (i32.const 1) (ref.func $missing))
    \\    (if (i32.eqz (ref.is_null (table.get (i32.const 1)))) (then (global.set $g (i32.const 1))))
    \\    (call_indirect (type $t) (local.get 0) (i32.const 1)))
    \\  (func (export "tail table") (param i32) (result i32)
    \\    (global.set $g (i32.const 1))
    \\    (return_call_indirect (type $t) (local.get 0) (i32.const 0)))
    \\  (func (export "call_ref") (param i32) (result i32)
    \\    (global.set $g (i32.const 1))
    \\    (call_ref $t (local.get 0) (ref.func $missing)))
    \\  (func (export "return_call_ref") (param i32) (result i32)
    \\    (global.set $g (i32.const 1))
    \\    (return_call_ref $t (local.get 0) (ref.func $missing)))
    \\  (func (export "other type") (param i32) (result i32)
    \\    (global.set $g (i32.const 1))
    \\    (call $other (i64.const 1) (f64.const 2) (v128.const i64x2 3 4) (i32.const 5) (i32.const 6) (i32.const 7) (i32.const 8) (i32.const 9) (i32.const 10) (local.get 0))
    \\    (drop) (drop) (i32.const 5))
    \\  (func (export "other type after ref.func") (param i32) (result i32)
    \\    (global.set $g (i32.const 1))
    \\    (table.set (i32.const 1) (ref.func $other))
    \\    (call_indirect (type $other) (i64.const 1) (f64.const 2) (v128.const i64x2 3 4) (i32.const 5) (i32.const 6) (i32.const 7) (i32.const 8) (i32.const 9) (i32.const 10) (local.get 0) (i32.const 1))
    \\    (drop) (drop) (i32.const 5))
    \\  (func (export "loop") (param i32) (result i32)
    \\    (local $i i32)
    \\    (loop $l
    \\      (if (i32.eq (local.get $i) (i32.const 3)) (then (global.set $g (i32.const 1)) (drop (call $missing (local.get 0)))))
    \\      (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (i32.const 6))))
    \\    (i32.const 5))
    \\  (func (export "table loop") (param i32) (result i32)
    \\    (local $i i32)
    \\    (loop $l
    \\      (if (i32.eq (local.get $i) (i32.const 3)) (then (global.set $g (i32.const 1)) (drop (call_indirect (type $t) (local.get 0) (i32.const 0)))))
    \\      (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (i32.const 6))))
    \\    (i32.const 5))
    \\  (func (export "wrong type") (param i32) (result i32)
    \\    (table.set (i32.const 1) (ref.func $other))
    \\    (call_indirect (type $t) (local.get 0) (i32.const 1))))
;

/// Calls a function of another module, which exports its import again.
const second_module =
    \\(module
    \\  (import "first" "again" (func $again (param i32) (result i32)))
    \\  (func (export "call") (param i32) (result i32) (drop (call $again (local.get 0))) (i32.const 5)))
;

fn assemble(arena: std.mem.Allocator, wat: []const u8) ![]const u8 {
    var module = try wabt.text.Parser.parseModule(arena, wat);
    return wabt.binary.writer.writeModule(arena, &module);
}

const CompiledConfig = struct {
    optimize: bool = true,
    tier: @TypeOf(aot_harness.g_jit_tier) = .ssa,
    /// Move to optimized code at the second loop header.
    osr: @TypeOf(aot_harness.g_osr) = .off,
    osr_threshold: i32 = 2,

    const all: []const CompiledConfig = if (builtin.cpu.arch == .x86_64)
        &.{ .{ .optimize = false }, .{}, .{ .tier = .baseline }, .{ .tier = .tiered }, .{ .tier = .tiered, .osr = .force } }
    else
        &.{ .{ .optimize = false }, .{} };

    fn apply(self: CompiledConfig) void {
        aot_harness.g_optimize = self.optimize;
        aot_harness.g_jit_tier = self.tier;
        aot_harness.g_osr = self.osr;
        aot_harness.g_osr_threshold = self.osr_threshold;
    }

    fn current() CompiledConfig {
        return .{ .optimize = aot_harness.g_optimize, .tier = aot_harness.g_jit_tier, .osr = aot_harness.g_osr, .osr_threshold = aot_harness.g_osr_threshold };
    }
};

fn expectCompiledTrap(h: *aot_harness.Harness, name: []const u8, reason: aot_runtime.TrapReason) !void {
    var results: [1]Value = undefined;
    try std.testing.expectError(error.WasmTrap, h.callValues(h.findFuncExport(name).?, &.{.{ .i32 = 7 }}, &results));
    try std.testing.expectEqual(reason, aot_runtime.lastTrapReason(h.inst));
}

test "a call of an unresolved import traps in compiled code" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const wasm = try assemble(arena.allocator(), test_module);

    const saved: CompiledConfig = .current();
    defer saved.apply();
    for (CompiledConfig.all) |config| {
        config.apply();
        const transfers = aot_harness.g_osr_transfers;
        for (calls) |name| {
            errdefer std.debug.print("{s}: {any}\n", .{ name, config });
            const h = try aot_harness.Harness.init(allocator, wasm);
            defer h.deinit();
            const unresolved = aot_runtime.firstUnresolvedImport(h.inst).?;
            try std.testing.expectEqualStrings("other", unresolved.field_name);
            try std.testing.expectEqual(error.UnknownImport, unresolved.reason);

            try expectCompiledTrap(h, name, .unresolved_import);
            // The trap came from the call, and the instance is still usable.
            var results: [1]Value = undefined;
            const progress = try h.callValues(h.findFuncExport("progress").?, &.{}, &results);
            try std.testing.expectEqual(@as(i32, 1), progress[0].i32);
        }
        // Both loops continue in optimized code before they reach the call.
        try std.testing.expectEqual(@as(u64, if (config.osr == .force) 2 else 0), aot_harness.g_osr_transfers - transfers);
    }
}

test "unresolved imports are different functions in compiled code" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const wasm = try assemble(arena.allocator(), test_module);

    const saved: CompiledConfig = .current();
    defer saved.apply();
    for (CompiledConfig.all) |config| {
        config.apply();
        errdefer std.debug.print("{any}\n", .{config});
        const h = try aot_harness.Harness.init(allocator, wasm);
        defer h.deinit();
        const functions = h.inst.host_functions;
        try std.testing.expect(functions[0] != functions[1] and functions[0] != functions[2] and functions[1] != functions[2]);

        // The reference is the third import, not the first one or the one of the same type.
        var buffer: [1]aot_runtime.ScalarResult = undefined;
        const reference = try h.callScalar(h.findFuncExport("reference").?, &.{}, &buffer);
        try std.testing.expectEqual(@as(?u64, 2), reference[0].funcref.index);
        // An indirect call with another type ends before the import is reached.
        try expectCompiledTrap(h, "wrong type", .unreachable_or_invalid_table_use);
    }
}

test "a call of an unresolved import traps behind another module" {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const first_wasm = try assemble(arena.allocator(), test_module);
    const second_wasm = try assemble(arena.allocator(), second_module);

    if (comptime aot_harness.can_exec_aot) {
        const first = try aot_harness.Harness.init(allocator, first_wasm);
        defer first.deinit();
        var registry = aot_harness.ImportRegistry.init(allocator);
        defer registry.deinit();
        try first.exportFunctionsToRegistry(&registry, "first");
        const second = try aot_harness.Harness.initWithRegistry(allocator, second_wasm, &registry);
        defer second.deinit();
        try std.testing.expectEqual(null, aot_runtime.firstUnresolvedImport(second.inst));
        try expectCompiledTrap(second, "call", .unresolved_import);
    }

    const first_module = try wamr.loader.load(first_wasm, arena.allocator());
    const first = try wamr.instance.instantiate(&first_module, allocator);
    defer wamr.instance.destroy(first);
    const module = try wamr.loader.load(second_wasm, arena.allocator());
    const second = try wamr.instance.instantiateWithImports(&module, allocator, .{
        .functions = &.{.{ .module_inst = first, .func_idx = first_module.findExport("again", .function).?.index }},
    });
    defer wamr.instance.destroy(second);
    try std.testing.expectEqual(null, wamr.instance.firstUnresolvedImport(second));
    try expectInterpreterTrap(second, "call", &.{.{ .i32 = 7 }});
}

/// Expect that the call of `name` ends at an import that is not linked.
fn expectInterpreterTrap(inst: *wamr.types.ModuleInstance, name: []const u8, args: []const Value) !void {
    const env = try wamr.exec_env.ExecEnv.create(inst, 4096, allocator);
    defer env.destroy();
    for (args) |arg| try env.push(arg);
    try std.testing.expectError(error.Unreachable, wamr.interp.executeFunction(env, inst.module.findExport(name, .function).?.index));
    try std.testing.expectEqualStrings("UnresolvedImport", env.host_trap.?.err_name);
}

test "a call of an unresolved import traps in the interpreter" {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const module = try wamr.loader.load(try assemble(arena.allocator(), test_module), arena.allocator());
    for (calls) |name| {
        errdefer std.debug.print("{s}\n", .{name});
        const inst = try wamr.instance.instantiate(&module, allocator);
        defer wamr.instance.destroy(inst);
        const unresolved = wamr.instance.firstUnresolvedImport(inst).?;
        try std.testing.expectEqualStrings("other", unresolved.field_name);
        try std.testing.expectEqual(error.UnknownImport, unresolved.reason);
        try expectInterpreterTrap(inst, name, &.{.{ .i32 = 7 }});
        try std.testing.expectEqual(@as(i32, 1), inst.globals[0].value.i32);
    }
}

test "the interpreter binds a host function only to an import of its own name and type" {
    const cases = [_]struct { import: []const u8, args: []const u8, reason: ?anyerror = null }{
        .{ .import = "\"wasi_snapshot_preview1\" \"fd_close\" (func $f (param i32) (result i32))", .args = "(i32.const 99)" },
        .{ .import = "\"wasi_snapshot_preview1\" \"fd_close\" (func $f (param i32) (result i64))", .args = "(i32.const 99)", .reason = error.IncompatibleImportType },
        .{ .import = "\"wasi_snapshot_preview1\" \"fd_close\" (func $f (param f64) (result i32))", .args = "(f64.const 99)", .reason = error.IncompatibleImportType },
        .{ .import = "\"wasi_unstable\" \"fd_other\" (func $f (param i32) (result i32))", .args = "(i32.const 99)", .reason = error.UnknownImport },
        .{ .import = "\"spectest\" \"print_i32\" (func $f (param i32))", .args = "(i32.const 1)" },
        .{ .import = "\"spectest\" \"print_i32\" (func $f (param i64))", .args = "(i64.const 1)", .reason = error.IncompatibleImportType },
        .{ .import = "\"spectest\" \"print_other\" (func $f (param i32))", .args = "(i32.const 1)", .reason = error.UnknownImport },
    };
    for (cases) |case| {
        errdefer std.debug.print("{s}\n", .{case.import});
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const has_result = std.mem.indexOf(u8, case.import, "(result") != null;
        const wat = try std.fmt.allocPrint(arena.allocator(), "(module (import {s}) (func (export \"run\") (result i32) (call $f {s}) {s} (i32.const 3)))", .{ case.import, case.args, if (has_result) "(drop)" else "" });
        const module = try wamr.loader.load(try assemble(arena.allocator(), wat), arena.allocator());
        const inst = try wamr.instance.instantiate(&module, allocator);
        defer wamr.instance.destroy(inst);
        const unresolved = wamr.instance.firstUnresolvedImport(inst);
        if (case.reason) |reason| {
            try std.testing.expectEqual(reason, unresolved.?.reason);
            try expectInterpreterTrap(inst, "run", &.{});
        } else {
            try std.testing.expectEqual(null, unresolved);
            const env = try wamr.exec_env.ExecEnv.create(inst, 4096, allocator);
            defer env.destroy();
            try wamr.interp.executeFunction(env, module.findExport("run", .function).?.index);
            try std.testing.expectEqual(@as(i32, 3), (try env.pop()).i32);
        }
    }
}

test "the interpreter does not confuse an unresolved import of a component with a linked one" {
    const io = std.testing.io;
    const path = "tests/regressions/unresolved-import/interpreter.wasm";
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(4096)) catch return error.SkipZigTest;
    defer allocator.free(bytes);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const component = try wamr.component_loader.load(bytes, arena.allocator());
    const cases = [_]struct { []const u8, anyerror!u32 }{
        .{ "linked", 5 },
        .{ "linked-tag", 6 },
        .{ "open", error.TrapInCoreFunction },
        .{ "open-memory", error.TrapInCoreFunction },
        // These core modules lack something else than a function, so they do not exist.
        .{ "no-memory", error.CoreInstanceNotAvailable },
        .{ "no-table", error.CoreInstanceNotAvailable },
        .{ "no-global", error.CoreInstanceNotAvailable },
        .{ "no-tag", error.CoreInstanceNotAvailable },
    };
    for (cases) |case| {
        errdefer std.debug.print("{s}\n", .{case[0]});
        // A trap ends an instance, so every case has its own.
        const inst = try wamr.component_instance.instantiate(&component, allocator);
        defer inst.deinit();
        var results = [_]wamr.component_instance.InterfaceValue{.{ .u32 = 0 }};
        const outcome = wamr.component_executor.callComponentFunc(inst, case[0], &.{}, &results, allocator);
        if (case[1]) |expected| {
            try outcome;
            try std.testing.expectEqual(expected, results[0].u32);
        } else |expected| try std.testing.expectError(expected, outcome);
    }
}
