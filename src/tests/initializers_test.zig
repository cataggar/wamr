//! Initial values of globals, memories and tables of modules compiled the way `wamrc` and components
//! do it. The spec tests build their modules in `aot_harness.zig` and compute these values there.

const std = @import("std");
const wamr = @import("wamr");
const wabt = @import("wabt");
const types = wamr.types;
const aot_harness = @import("aot_harness.zig");
const compile = wamr.component_aot_compile;
const allocator = std.testing.allocator;

/// Caller owns the result.
fn assemble(wat: []const u8) ![]u8 {
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    var module = try wabt.text.Parser.parseModule(arena.allocator(), wat);
    return allocator.dupe(u8, try wabt.binary.writer.writeModule(arena.allocator(), &module));
}

const Instance = struct {
    module: wamr.aot_loader.AotModule,
    inst: *wamr.aot_runtime.AotInstance,

    /// `imported` is the value of the only imported global, if there is one.
    fn init(self: *Instance, wat: []const u8, imported: ?types.Value) !void {
        const wasm = try assemble(wat);
        defer allocator.free(wasm);
        const cwasm = try compile.compileCoreWasm(allocator, wasm, .{});
        defer allocator.free(cwasm);
        self.module = try wamr.aot_loader.load(cwasm, allocator);
        errdefer wamr.aot_loader.unload(&self.module, allocator);
        var overrides: [1]?*types.GlobalInstance = .{null};
        if (imported) |value| {
            const global = try allocator.create(types.GlobalInstance);
            global.* = .{ .global_type = .{ .val_type = if (value == .i64) .i64 else .i32, .mutability = .immutable }, .value = value };
            overrides[0] = global;
        }
        defer if (overrides[0]) |global| global.release(allocator);
        self.inst = try wamr.aot_runtime.instantiateWithOverrides(&self.module, allocator, &.{}, &.{}, if (imported == null) &.{} else &overrides, &.{}, &.{});
        errdefer wamr.aot_runtime.destroy(self.inst);
        try wamr.aot_runtime.mapCodeExecutable(self.inst);
    }

    fn deinit(self: *Instance) void {
        wamr.aot_runtime.destroy(self.inst);
        wamr.aot_loader.unload(&self.module, allocator);
    }

    fn call(self: *Instance, arg: i32) !i32 {
        const index = wamr.aot_runtime.findExportFunc(self.inst, "run") orelse return error.TestFailed;
        var results: [1]wamr.aot_runtime.ScalarResult = undefined;
        return (try wamr.aot_runtime.callFuncScalar(self.inst, index, &.{.i32}, &.{.i32}, &.{.{ .i32 = arg }}, &results))[0].i32;
    }
};

/// Table slots 3 and 4 return 7 and 8.
fn expectElements(comptime fields: []const u8, imported: ?types.Value) !void {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const wat = "(module (type $f (func (result i32)))" ++ fields ++
        \\  (func $seven (type $f) (i32.const 7))
        \\  (func $eight (type $f) (i32.const 8))
        \\  (func (export "run") (param i32) (result i32) (call_indirect $t (type $f) (local.get 0))))
    ;
    var instance: Instance = undefined;
    try instance.init(wat, imported);
    defer instance.deinit();
    try std.testing.expectEqual(7, try instance.call(3));
    try std.testing.expectEqual(8, try instance.call(4));
}

test "active element segments go where their offset says" {
    try expectElements("(table $t 6 funcref) (elem (table $t) (i32.const 3) func $seven $eight)", null);
    try expectElements("(global $g i32 (i32.const 3)) (table $t 6 funcref) (elem (table $t) (global.get $g) func $seven $eight)", null);
    try expectElements("(import \"e\" \"g\" (global $g i32)) (table $t 6 funcref) (elem (table $t) (global.get $g) func $seven $eight)", .{ .i32 = 3 });
    try expectElements(
        \\(global $a i32 (i32.mul (i32.const 3) (i32.const 5))) (global $b i32 (i32.const 18)) (table $t 6 funcref)
        \\(elem (table $t) (offset (i32.sub (global.get $b) (global.get $a))) func $seven $eight)
    , null);
    try expectElements("(table $t 6 funcref) (elem (table $t) (offset (i32.sub (i32.const 5) (i32.const 2))) func $seven $eight)", null);
    // 2 * (g - 1) + 1, with an intermediate result below zero
    try expectElements(
        \\(import "e" "g" (global $g i32)) (table $t 6 funcref)
        \\(elem (table $t) (offset (i32.add (i32.mul (i32.const 2) (i32.sub (global.get $g) (i32.const 6))) (i32.const 11))) func $seven $eight)
    , .{ .i32 = 2 });
    // The second table has its own copy of the code.
    try expectElements("(global $g i32 (i32.const 3)) (table 1 funcref) (table $t 6 funcref) (elem (table $t) (global.get $g) func $seven $eight)", null);
}

test "elements from globals" {
    try expectElements(
        \\(global $a funcref (ref.func $seven)) (global $b funcref (global.get $a))
        \\(table $t 6 funcref) (elem (table $t) (i32.const 3) funcref (global.get $b) (ref.func $eight))
    , null);
}

test "declarative segments keep the numbers of later ones" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    var instance: Instance = undefined;
    // WABT writes passive segments of function indices as declarative ones; expressions are fine.
    try instance.init(
        \\(module (type $f (func (result i32)))
        \\  (table $t 2 funcref)
        \\  (elem declare func $seven)
        \\  (elem $p funcref (ref.func $eight) (ref.func $seven))
        \\  (func $seven (type $f) (i32.const 7))
        \\  (func $eight (type $f) (i32.const 8))
        \\  (func (export "run") (param i32) (result i32)
        \\    (table.init $t $p (i32.const 0) (i32.const 0) (i32.const 2))
        \\    (call_indirect $t (type $f) (local.get 0))))
    , null);
    defer instance.deinit();
    try std.testing.expectEqual(8, try instance.call(0));
    try std.testing.expectEqual(7, try instance.call(1));
}

test "an element segment past the end of its table fails" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const wat =
        \\(module (import "e" "g" (global $g i32)) (table 6 funcref) (elem (global.get $g) func $f)
        \\  (func $f) (func (export "run") (param i32) (result i32) (local.get 0)))
    ;
    var instance: Instance = undefined;
    for ([_]i32{ 6, -1 }) |offset| {
        try std.testing.expectError(error.ElemSegmentOutOfBounds, instance.init(wat, .{ .i32 = offset }));
    }
    try instance.init(wat, .{ .i32 = 5 });
    instance.deinit();
}

test "data offsets from extended constant expressions" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    var instance: Instance = undefined;
    try instance.init(
        \\(module (import "e" "g" (global $g i32)) (memory 1)
        \\  (data (offset (i32.add (global.get $g) (i32.const -4))) "abc")
        \\  (func (export "run") (param i32) (result i32) (i32.load8_u (local.get 0))))
    , .{ .i32 = 20 });
    defer instance.deinit();
    try std.testing.expectEqual('a', try instance.call(16));
    try std.testing.expectEqual('c', try instance.call(18));
    try std.testing.expectEqual(0, try instance.call(20));
}

test "globals of a module that imports one" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    // The arguments select $copy, $sum, $constant, $wide and the imported global.
    const wat =
        \\(module (import "e" "g" (global $g i32))
        \\  (global $constant i32 (i32.const 5))
        \\  (global $copy i32 (global.get $g))
        \\  (global $vector v128 (v128.const i32x4 1 2 3 4))
        \\  (global $sum (mut i32) (i32.sub (global.get $copy) (i32.const 10)))
        \\  (global $wide i64 (i64.mul (i64.const 3) (i64.const 0x100000001)))
        \\  (func (export "run") (param i32) (result i32)
        \\    (global.set $sum (i32.add (global.get $sum) (i32.const 1)))
        \\    (block (block (block (block (block (br_table 0 1 2 3 4 (local.get 0)))
        \\      (return (global.get $copy))) (return (global.get $sum))) (return (global.get $constant)))
        \\      (return (i32.wrap_i64 (i64.shr_u (global.get $wide) (i64.const 32)))))
        \\    (i32.add (global.get $g) (i32x4.extract_lane 3 (global.get $vector)))))
    ;
    var instance: Instance = undefined;
    try instance.init(wat, .{ .i32 = 3 });
    defer instance.deinit();
    for ([_]i32{ 3, -5, 5, 3, 7 }, 0..) |expected, i| try std.testing.expectEqual(expected, try instance.call(@intCast(i)));
}

test "tables with an initial value" {
    // The segment comes after it.
    try expectElements(
        \\(table 1 funcref) (table $t 5 funcref (ref.func $seven))
        \\(elem (table $t) (i32.const 4) func $eight)
    , null);
}

test "initializers that cannot be computed are refused" {
    inline for (.{
        .{ error.UnsupportedElementSegment, "(import \"e\" \"r\" (global $r funcref)) (table 1 funcref) (elem (i32.const 0) funcref (global.get $r))" },
        .{ error.UnsupportedElementSegment, "(import \"e\" \"a\" (global $a i32)) (import \"e\" \"b\" (global $b i32)) (table 1 funcref) (func $f) (elem (offset (i32.add (global.get $a) (global.get $b))) func $f)" },
        // Only immutable globals are allowed in an initializer.
        .{ error.UnsupportedDataSegmentOffset, "(import \"e\" \"g\" (global $g (mut i32))) (memory 1) (data (offset (i32.add (global.get $g) (i32.const 1))) \"x\")" },
        .{ error.UnsupportedElementSegment, "(import \"e\" \"g\" (global $g (mut i32))) (table 1 funcref) (func $f) (elem (offset (i32.add (global.get $g) (i32.const 1))) func $f)" },
        .{ error.UnsupportedGlobalInitializer, "(import \"e\" \"g\" (global $g (mut i32))) (global i32 (i32.sub (global.get $g) (i32.const 1)))" },
        .{ error.UnsupportedDataSegmentOffset, "(memory i64 1) (data (i64.const 0) \"x\")" },
        .{ error.UnsupportedGlobalInitializer, "(import \"e\" \"r\" (global $r funcref)) (global funcref (global.get $r))" },
        .{ error.UnsupportedGlobalInitializer, "(import \"e\" \"a\" (global $a i32)) (global i32 (i32.mul (global.get $a) (global.get $a)))" },
        .{ error.UnsupportedTableInitializer, "(import \"e\" \"r\" (global $r funcref)) (table 1 funcref (global.get $r))" },
        .{ error.UnsupportedDataSegmentOffset, "(import \"e\" \"a\" (global $a i32)) (import \"e\" \"b\" (global $b i32)) (memory 1) (data (offset (i32.add (global.get $a) (global.get $b))) \"x\")" },
    }) |case| {
        const wasm = try assemble("(module " ++ case[1] ++ ")");
        defer allocator.free(wasm);
        try std.testing.expectError(case[0], compile.compileCoreWasm(allocator, wasm, .{}));
    }
}
