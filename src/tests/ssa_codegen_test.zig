//! Regression tests for values the optimizing (SSA) backend must keep live,
//! reduced from random-program differential runs against the interpreter.

const std = @import("std");
const wamr = @import("wamr");
const wabt = @import("wabt");

const aot_loader = wamr.aot_loader;
const aot_runtime = wamr.aot_runtime;
const types = wamr.types;

const supported = switch (@import("builtin").cpu.arch) {
    .x86_64, .aarch64 => true,
    else => false,
};

/// Compile `wat` with the full optimization pipeline and call `run`, whose
/// parameters and results are all i64.
fn expectRun(comptime wat: []const u8, args: []const i64, expected: []const i64) !void {
    if (comptime !supported) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var parsed = try wabt.text.Parser.parseModule(gpa, wat);
    defer parsed.deinit();
    const wasm = try wabt.binary.writer.writeModule(gpa, &parsed);
    defer gpa.free(wasm);
    const cwasm = try wamr.component_aot_compile.compileCoreWasm(gpa, wasm, .{ .jit_tier = .ssa, .pass_preset = .full });
    defer gpa.free(cwasm);
    var module = try aot_loader.load(cwasm, gpa);
    defer aot_loader.unload(&module, gpa);
    const inst = try aot_runtime.instantiate(&module, gpa);
    defer aot_runtime.destroy(inst);
    try aot_runtime.mapCodeExecutable(inst);

    var values: [8]types.Value = undefined;
    for (values[0..args.len], args) |*v, a| v.* = .{ .i64 = a };
    const kinds: [8]types.ValType = @splat(.i64);
    var buffer: [8]aot_runtime.ScalarResult = undefined;
    const func_idx = aot_runtime.findExportFunc(inst, "run").?;
    const results = try aot_runtime.callFuncScalar(inst, func_idx, kinds[0..args.len], kinds[0..expected.len], values[0..args.len], &buffer);
    for (expected, results) |want, got| try std.testing.expectEqual(want, got.i64);
}

test "SSA codegen: float min, max and copysign preserve live integer registers" {
    // Five values live across each operation occupy every caller-saved
    // allocatable register, so any undeclared scratch use hits one of them.
    inline for (.{ "f32", "f64" }) |ty| {
        inline for (.{ "min", "max", "copysign" }) |op| {
            const wat = std.fmt.comptimePrint(
                \\(module (func (export "run") (param $a i64) (param $b i64) (param $c i64) (param $d i64) (param $e i64) (result i64)
                \\  (local $f {[ty]s})
                \\  (local.set $f ({[ty]s}.{[op]s} ({[ty]s}.convert_i64_s (local.get $a)) ({[ty]s}.convert_i64_s (local.get $b))))
                \\  (i64.add (i64.mul (local.get $a) (i64.const 1000000))
                \\    (i64.add (i64.mul (local.get $b) (i64.const 100000))
                \\      (i64.add (i64.mul (local.get $c) (i64.const 10000))
                \\        (i64.add (i64.mul (local.get $d) (i64.const 1000))
                \\          (i64.add (i64.mul (local.get $e) (i64.const 100)) (i64.trunc_{[ty]s}_s (local.get $f)))))))))
            , .{ .ty = ty, .op = op });
            try expectRun(wat, &.{ 1, 2, 3, 4, 5 }, &.{if (comptime std.mem.eql(u8, op, "max")) 1234502 else 1234501});
        }
    }
}

test "SSA codegen: a constant that seeds a loop counter keeps its value" {
    try expectRun(
        \\(module (memory 1)
        \\  (func (export "run") (param $x i64) (result i64)
        \\    (local $n i32)
        \\    (loop $l
        \\      (local.set $x (i64.add (local.get $x) (i64.extend_i32_u (memory.grow (i32.const 0)))))
        \\      (br_if $l (i32.lt_u (local.tee $n (i32.add (local.get $n) (i32.const 1))) (i32.const 5))))
        \\    (local.get $x)))
    , &.{10}, &.{15});
}

test "SSA codegen: a loop phi does not overwrite its initial value used after the loop" {
    try expectRun(
        \\(module (func (export "run") (param $x i64) (param $n i64) (result i64 i64)
        \\  (local $init i64) (local $last i64)
        \\  (local.tee $init (i64.clz (local.get $x)))
        \\  (loop $l (param i64)
        \\    (local.set $last)
        \\    (i64.const 7)
        \\    (br_if $l (i32.wrap_i64 (local.tee $n (i64.sub (local.get $n) (i64.const 1)))))
        \\    (drop))
        \\  (local.get $init) (local.get $last)))
    , &.{ 1, 5 }, &.{ 63, 7 });
}
