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
        const value = imported orelse return self.link(wat, &.{});
        const global = try allocator.create(types.GlobalInstance);
        global.* = .{ .global_type = .{ .val_type = if (value == .i64) .i64 else .i32, .mutability = .immutable }, .value = value };
        defer global.release(allocator);
        return self.link(wat, &.{global});
    }

    fn link(self: *Instance, wat: []const u8, globals: []const ?*types.GlobalInstance) !void {
        const wasm = try assemble(wat);
        defer allocator.free(wasm);
        const cwasm = try compile.compileCoreWasm(allocator, wasm, .{});
        defer allocator.free(cwasm);
        self.module = try wamr.aot_loader.load(cwasm, allocator);
        errdefer wamr.aot_loader.unload(&self.module, allocator);
        self.inst = try wamr.aot_runtime.instantiateWithOverrides(&self.module, allocator, &.{}, &.{}, globals, &.{}, &.{});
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

test "an immutable global is imported as a supertype of its type" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const types_of_exporter =
        \\(module
        \\  (type $super (sub (func (result i32)))) (type $middle (sub $super (func (result i32)))) (type $sub (sub $middle (func (result i32))))
        \\  (func $f (type $sub) (i32.const 5)) (elem declare func $f)
    ;
    const importing =
        \\(module
        \\  (type $super (sub (func (result i32)))) (import "a" "g" (global $g (ref null $super)))
        \\  (func (export "run") (param i32) (result i32) (ref.is_null (global.get $g))))
    ;
    var exporter: Instance = undefined;
    try exporter.init(types_of_exporter ++ "(global (export \"g\") (ref null $sub) (ref.null $sub)))", null);
    defer exporter.deinit();
    var importer: Instance = undefined;
    try importer.link(importing, exporter.inst.globals);
    defer importer.deinit();
    try std.testing.expectEqual(1, try importer.call(0));
    var refused: Instance = undefined;
    try std.testing.expectError(error.IncompatibleImport, refused.link(
        \\(module (type $other (sub (func (result i64)))) (import "a" "g" (global (ref null $other))))
    , exporter.inst.globals));

    // A function runs only with the memory and globals of its own instance.
    var exporter_of_function: Instance = undefined;
    try exporter_of_function.init(types_of_exporter ++ "(global (export \"g\") (ref null $sub) (ref.func $f)))", null);
    defer exporter_of_function.deinit();
    try std.testing.expectError(error.IncompatibleImport, refused.link(importing, exporter_of_function.inst.globals));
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

test "segments are written in order, elements before data" {
    // The third module fails at its second segment, the fourth at its data, the last at an element.
    try @import("trap_order_test.zig").expectModesPass(&.{.aot}, allocator, "segment-order",
        \\(module $m
        \\  (type $f (func (result i32)))
        \\  (table (export "table") 10 funcref) (table $second (export "second") 2 funcref) (memory (export "memory") 1)
        \\  (func (export "call") (param i32) (result i32) (call_indirect (type $f) (local.get 0)))
        \\  (func (export "call second") (param i32) (result i32) (call_indirect $second (type $f) (local.get 0)))
        \\  (func (export "load") (param i32) (result i32) (i32.load8_u (local.get 0))))
        \\(register "m")
        \\(assert_trap (module
        \\  (import "m" "table" (table $t 10 funcref)) (import "m" "second" (table $s 2 funcref)) (import "m" "memory" (memory 1))
        \\  (func $f (result i32) (i32.const 11))
        \\  (elem (table $s) (i32.const 1) func $f) (elem (table $t) (i32.const 9) func $f $f) (elem (table $t) (i32.const 0) func $f)
        \\  (data (i32.const 3) "a")) "out of bounds table access")
        \\(assert_return (invoke $m "call second" (i32.const 1)) (i32.const 11))
        \\(assert_trap (invoke $m "call" (i32.const 9)) "uninitialized element")
        \\(assert_trap (invoke $m "call" (i32.const 0)) "uninitialized element")
        \\(assert_return (invoke $m "load" (i32.const 3)) (i32.const 0))
        \\(assert_trap (module
        \\  (import "m" "table" (table 10 funcref)) (import "m" "memory" (memory 1))
        \\  (func $f (result i32) (i32.const 12))
        \\  (data (i32.const 4) "b") (data (i32.const 65536) "c") (data (i32.const 5) "d")
        \\  (elem (i32.const 7) func $f)) "out of bounds memory access")
        \\(assert_return (invoke $m "call" (i32.const 7)) (i32.const 12))
        \\(assert_return (invoke $m "load" (i32.const 4)) (i32.const 98))
        \\(assert_return (invoke $m "load" (i32.const 5)) (i32.const 0))
    );
}

test "a segment that is out of bounds is reported in order" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    var instance: Instance = undefined;
    try std.testing.expectError(error.ElemSegmentOutOfBounds, instance.init(
        \\(module (memory 1) (table 1 funcref) (func $f) (data (i32.const 65536) "x") (elem (i32.const 1) func $f))
    , null));
}

test "offsets keep 64 bits" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    var instance: Instance = undefined;
    inline for (.{ "(i64.const 0x100000001)", "(global.get $far)", "(offset (i64.add (global.get $far) (i64.const 0)))" }) |offset| {
        try std.testing.expectError(error.ElemSegmentOutOfBounds, instance.init(
            "(module (global $far i64 (i64.const 0x100000001)) (table i64 3 funcref) (func $f) (elem " ++ offset ++ " func $f))",
            null,
        ));
    }
}

test "initializers of the wrong type are refused" {
    inline for (.{
        "(memory i64 1) (data (offset (i32.add (i32.const 1) (i32.const 2))) \"x\")",
        "(memory 1) (data (i64.const 1) \"x\")",
        "(memory 1) (data (offset (i64.add (i64.const 1) (i64.const 1))) \"x\")",
        "(memory 1) (global $g i64 (i64.const 1)) (data (global.get $g) \"x\")",
        "(memory 1) (global $g f32 (f32.const 1)) (data (global.get $g) \"x\")",
        "(import \"e\" \"g\" (global $g i64)) (memory 1) (data (global.get $g) \"x\")",
        "(table 3 funcref) (func $f) (elem (i64.const 1) func $f)",
        "(table 3 funcref) (func $f) (elem (offset (i64.add (i64.const 1) (i64.const 1))) func $f)",
        "(table i64 3 funcref) (func $f) (elem (offset (i32.add (i32.const 1) (i32.const 1))) func $f)",
        "(import \"e\" \"g\" (global $g i32)) (table i64 3 funcref) (func $f) (elem (global.get $g) func $f)",
        "(import \"e\" \"t\" (table 3 funcref)) (table i64 3 funcref) (func $f) (elem (table 0) (offset (i64.sub (i64.const 1) (i64.const 1))) func $f)",
        "(global i64 (i32.add (i32.const 1) (i32.const 1)))",
        "(global i32 (i32.add (i32.const 1) (i64.const 1)))",
        "(import \"e\" \"g\" (global $g f64)) (global f32 (global.get $g))",
        "(global $g i32 (i32.const 1)) (global f32 (global.get $g))",
        "(func $f) (global externref (ref.func $f))",
        "(func $f) (table 1 externref (ref.func $f))",
        "(func $f) (table 1 externref) (elem (i32.const 0) externref (ref.func $f))",
        "(global $g i32 (i32.const 1)) (table 1 funcref (global.get $g))",
        "(global $g i32 (i32.const 1)) (table 1 funcref) (elem (i32.const 0) funcref (global.get $g))",
        // A null has a type too.
        "(global $n funcref (ref.null func)) (global externref (global.get $n))",
        "(global $n funcref (ref.null func)) (table 1 externref) (elem (i32.const 0) externref (global.get $n))",
        "(global $n externref (ref.null extern)) (table 1 funcref (global.get $n))",
        "(global $n externref (ref.null extern)) (table 1 funcref) (elem funcref (global.get $n))",
    }) |fields| {
        const wasm = try assemble("(module " ++ fields ++ ")");
        defer allocator.free(wasm);
        if (compile.compileCoreWasm(allocator, wasm, .{})) |cwasm| {
            allocator.free(cwasm);
            std.debug.print("accepted: {s}\n", .{fields});
            return error.TestUnexpectedResult;
        } else |_| {}
    }
}

/// The first module is instantiated without imports, the others get its exports as "m".
/// `arena` must live as long as the result.
fn instantiateCores(
    arena: std.mem.Allocator,
    sources: []const struct { wat: []const u8, compiled: bool = true },
    lazy_jit_attach: ?wamr.component_core_backend.LazyJitAttachHook,
) !*wamr.component_instance.ComponentInstance {
    const component_types = wamr.component_types;
    const modules = try arena.alloc(component_types.CoreModule, sources.len);
    const instances = try arena.alloc(component_types.CoreInstanceExpr, sources.len);
    var compiled: std.ArrayList(wamr.component_instance.PrecompiledCore) = .empty;
    for (sources, modules, instances, 0..) |source, *module, *instance, i| {
        var parsed = try wabt.text.Parser.parseModule(arena, source.wat);
        module.* = .{ .data = try wabt.binary.writer.writeModule(arena, &parsed) };
        instance.* = .{ .instantiate = .{
            .module_idx = @intCast(i),
            .args = if (i == 0) &.{} else &.{.{ .name = "m", .instance_idx = 0 }},
        } };
        if (source.compiled) try compiled.append(arena, .{
            .module_idx = @intCast(i),
            .cwasm_bytes = try compile.compileCoreWasm(arena, module.data, .{}),
        });
    }
    const component = try arena.create(component_types.Component);
    component.* = .{
        .core_modules = modules,
        .core_instances = instances,
        .core_types = &.{},
        .components = &.{},
        .instances = &.{},
        .aliases = &.{},
        .types = &.{},
        .canons = &.{},
        .imports = &.{},
        .exports = &.{},
    };
    return wamr.component_instance.instantiateWithOptions(component, allocator, .{
        .precompiled_cores = compiled.items,
        .lazy_jit_attach = lazy_jit_attach,
    });
}

/// Calls the function in slot 0 of its table. The start functions count at addresses 0 and 4.
const core_with_table =
    \\(module (type $f (func (result i32))) (table (export "t") 2 funcref) (memory (export "mem") 1)
    \\  (func (export "call") (result i32) (call_indirect (type $f) (i32.const 0)))
    \\  (func $start (i32.store (i32.const 0) (i32.add (i32.load (i32.const 0)) (i32.const 1)))) (start $start))
;
const core_imports =
    \\(import "m" "t" (table 2 funcref)) (import "m" "mem" (memory 1))
    \\(func $start (i32.store (i32.const 4) (i32.add (i32.load (i32.const 4)) (i32.const 1)))) (start $start)
    \\(func $f (result i32) (i32.const 13)) (elem (i32.const 0) func $f)
;

fn callCompiledCore(inst: *wamr.aot_runtime.AotInstance) !i32 {
    const index = wamr.aot_runtime.findExportFunc(inst, "call") orelse return error.TestFailed;
    var results: [1]wamr.aot_runtime.ScalarResult = undefined;
    return (try wamr.aot_runtime.callFuncScalar(inst, index, &.{}, &.{.i32}, &.{}, &results))[0].i32;
}

test "elements of a core instance that failed can be called" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    for ([_][]const u8{
        "(module " ++ core_imports ++ "(elem (i32.const 2) func $f))",
        "(module " ++ core_imports ++ "(data (i32.const 65536) \"x\"))",
    }) |failing| {
        const instance = try instantiateCores(arena.allocator(), &.{
            .{ .wat = core_with_table },
            .{ .wat = failing },
            .{ .compiled = false, .wat =
            \\(module (type $f (func (result i32))) (import "m" "t" (table 2 funcref))
            \\  (func (export "call") (result i32) (call_indirect (type $f) (i32.const 0))))
            },
        }, null);
        defer instance.deinit();
        try std.testing.expect(instance.core_instances[1].backend() == null);
        const exporter = instance.core_instances[0].aot_inst orelse return error.TestFailed;
        // The interpreter did not try again and replace the owner of the element.
        const element = exporter.tables[0].elements[0];
        try std.testing.expectEqual(1, instance.failed_core_instances.items.len);
        try std.testing.expect(element.aot_inst == @as(?*anyopaque, instance.failed_core_instances.items[0].aot_inst.?));
        try std.testing.expect(element.module_inst == null);
        try std.testing.expectEqual(13, try callCompiledCore(exporter));

        // The interpreter does not call compiled functions, but says so.
        const interpreted = instance.core_instances[2].module_inst orelse return error.TestFailed;
        const env = try wamr.exec_env.ExecEnv.create(interpreted, 1024, allocator);
        defer env.destroy();
        try std.testing.expectError(error.IndirectCallTypeMismatch, wamr.interp.executeFunction(env, 0));

        // Only the start function of the complete instance runs.
        try instance.linkImports(.empty);
        try std.testing.expectEqualSlices(u8, &.{ 1, 0, 0, 0, 0 }, exporter.memories[0].data[0..5]);
    }
}

test "a start function that traps runs once" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    const instance = try instantiateCores(arena.allocator(), &.{
        .{ .wat = core_with_table },
        .{ .wat =
        \\(module (import "m" "mem" (memory 1)) (func $start
        \\  (i32.store (i32.const 4) (i32.add (i32.load (i32.const 4)) (i32.const 1))) unreachable) (start $start))
        },
    }, null);
    defer instance.deinit();
    const memory = instance.core_instances[0].aot_inst.?.memories[0];
    try std.testing.expectError(error.StartFunctionFailed, instance.linkImports(.empty));
    try std.testing.expectError(error.LinkAlreadyPoisoned, instance.linkImports(.empty));
    try std.testing.expectEqualSlices(u8, &.{ 1, 0, 0, 0, 1 }, memory.data[0..5]);
}

test "nothing is written before the interpreter takes over" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const core_backend = wamr.component_core_backend;
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    var context: u8 = 0;
    const instance = try instantiateCores(arena.allocator(), &.{
        .{ .wat = core_with_table },
        .{ .wat =
        \\(module (import "m" "t" (table 2 funcref)) (func $f (result i32) (i32.const 13)) (elem (i32.const 0) func $f)
        \\  (global $n (export "n") (mut i32) (i32.const 0))
        \\  (func $start (global.set $n (i32.add (global.get $n) (i32.const 1)))) (start $start))
        },
    }, .{ .ctx = &context, .attach_fn = struct {
        fn attach(_: *anyopaque, core: *const core_backend.PrecompiledCore, _: *wamr.aot_runtime.AotInstance, _: std.mem.Allocator) core_backend.LazyJitAttachError!?core_backend.LazyJitHandle {
            return if (core.module_idx == 1) error.LazyJitSidecarUnavailable else null;
        }
    }.attach });
    defer instance.deinit();
    const exporter = instance.core_instances[0].aot_inst orelse return error.TestFailed;
    const interpreted = instance.core_instances[1].module_inst orelse return error.TestFailed;
    try std.testing.expect(exporter.tables[0].elements[0].module_inst == interpreted);
    // Compiled code would find a function of the instance here that was given up.
    try std.testing.expectEqual(0, exporter.tables[0].native_backing[0]);
    try instance.linkImports(.empty);
    try std.testing.expectEqual(1, interpreted.globals[0].value.i32);
}

test "data offsets from extended constant expressions" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    var instance: Instance = undefined;
    try instance.init(
        \\(module (import "e" "g" (global $g i32)) (memory 1)
        \\  (data (offset (i32.add (global.get $g) (i32.const -4))) "abc") (data $passive "xyz")
        \\  (func (export "run") (param i32) (result i32)
        \\    (memory.init $passive (i32.const 40) (i32.const 1) (i32.const 1)) (i32.load8_u (local.get 0))))
    , .{ .i32 = 20 });
    defer instance.deinit();
    try std.testing.expectEqual('a', try instance.call(16));
    try std.testing.expectEqual('c', try instance.call(18));
    try std.testing.expectEqual(0, try instance.call(20));
    // The first segment does not change the number of the second one.
    try std.testing.expectEqual('y', try instance.call(40));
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
        // Only immutable globals are allowed in an initializer; the loader refuses these.
        .{ error.CoreCompileFailed, "(import \"e\" \"g\" (global $g (mut i32))) (memory 1) (data (offset (i32.add (global.get $g) (i32.const 1))) \"x\")" },
        .{ error.CoreCompileFailed, "(import \"e\" \"g\" (global $g (mut i32))) (table 1 funcref) (func $f) (elem (offset (i32.add (global.get $g) (i32.const 1))) func $f)" },
        .{ error.CoreCompileFailed, "(import \"e\" \"g\" (global $g (mut i32))) (global i32 (i32.sub (global.get $g) (i32.const 1)))" },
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

test "damaged compiled modules are refused without leaks" {
    const wasm = try assemble(
        \\(module $named
        \\  (import "e" "f" (func $imported (param i32) (result i64))) (import "e" "t" (table 2 funcref))
        \\  (import "e" "m" (memory 1 2)) (import "e" "g" (global $g i32)) (import "e" "tag" (tag (param i32)))
        \\  (table 3 9 funcref (ref.func $run)) (tag $tag (param i64))
        \\  (global i32 (i32.add (global.get $g) (i32.const 1))) (global (mut v128) (v128.const i32x4 1 2 3 4))
        \\  (data (global.get $g) "active") (data $passive "passive")
        \\  (elem (global.get $g) func $run $start) (elem declare func $start) (elem $e funcref (ref.func $run) (ref.null func))
        \\  (func $start) (start $start)
        \\  (func $run (export "run") (param f32) (result f64) (f64.const 1)))
    );
    defer allocator.free(wasm);
    const cwasm = try compile.compileCoreWasm(allocator, wasm, .{});
    defer allocator.free(cwasm);
    for (0..cwasm.len) |len| {
        const module = wamr.aot_loader.load(cwasm[0..len], allocator) catch continue;
        wamr.aot_loader.unload(&module, allocator);
    }
    const changed = try allocator.dupe(u8, cwasm);
    defer allocator.free(changed);
    for (changed, cwasm) |*byte, original| {
        defer byte.* = original;
        for ([_]u8{ 1, 2, 0x80, 0xff }) |bits| {
            byte.* = original ^ bits;
            const module = wamr.aot_loader.load(changed, allocator) catch continue;
            wamr.aot_loader.unload(&module, allocator);
        }
    }
    // Larger counts than there are bytes.
    var limited: std.heap.FixedBufferAllocator = .init(changed);
    for ([_]u32{ 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15 }) |section| {
        var file: [20]u8 = undefined;
        for ([_]u32{ types.aot_magic, types.aot_version, section, 4, std.math.maxInt(u32) }, 0..) |word, i|
            std.mem.writeInt(u32, file[4 * i ..][0..4], word, .little);
        try std.testing.expectError(error.UnexpectedEnd, wamr.aot_loader.load(&file, limited.allocator()));
    }
}
