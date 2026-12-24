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

test "SSA codegen: LICM does not hoist a use above a definition outside the loop" {
    // Folding `(if (i32.const 1))` leaves the second `i64.ctz` in an unreachable
    // block of the loop, while its operand is defined on the path that returns.
    try expectRun(
        \\(module (func (export "run") (param $x i64) (param $n i64) (result i64)
        \\  (local $y i64) (local $acc i64)
        \\  (loop $l
        \\    (if (i64.eqz (i64.rem_u (local.get $n) (i64.const 3)))
        \\      (then
        \\        (local.set $y (i64.popcnt (local.get $x)))
        \\        (if (i32.const 1) (then (return (i64.ctz (local.get $y)))))
        \\        (local.set $acc (i64.ctz (local.get $y)))))
        \\    (br_if $l (i32.wrap_i64 (local.tee $n (i64.sub (local.get $n) (i64.const 1))))))
        \\  (local.get $acc)))
    , &.{ 0xf0, 5 }, &.{2});
}

test "SSA codegen: LICM keeps values of a nested loop's new preheader below it" {
    // The f64 constant is hoisted out of the inner loop first; its use after
    // that loop must not then be hoisted above it.
    try expectRun(
        \\(module (memory 1) (global $g i32 (i32.const 1))
        \\  (func (export "run") (param $x i64) (result i64)
        \\    (local $n i32) (local $out i64) (local $f f64) (local $p i32)
        \\    (local.set $n (i32.const 107))
        \\    (loop $outer
        \\      (if (global.get $g)
        \\        (then
        \\          (i32.const 0)
        \\          (loop $mid (param i32)
        \\            (loop $inner
        \\              (local.set $n (i32.sub (local.get $n) (i32.const 1)))
        \\              (local.set $f (f64.const -49177478.03125))
        \\              (if (i32.load8_u offset=33 (local.get $p)) (then))
        \\              (br_if $inner (local.get $n)))
        \\            (drop)
        \\            (local.set $out (i64.trunc_sat_f64_s (local.get $f))))))
        \\      (br_if $outer (local.get $n)))
        \\    (i64.add (local.get $out) (local.get $x))))
    , &.{8}, &.{-49177470});
}

test "SSA codegen: chains of widening and float sign folds keep their value" {
    try expectRun(
        \\(module (func (export "run") (param $x i64) (result i64 i64 i64 i64)
        \\  (local $i i32) (local $f f64)
        \\  (local.set $i (i32.wrap_i64 (local.get $x)))
        \\  (local.set $f (f64.convert_i64_s (local.get $x)))
        \\  (i64.extend_i32_s (i32.wrap_i64 (i64.extend_i32_u (i32.wrap_i64 (i64.extend_i32_s (local.get $i))))))
        \\  (i64.trunc_f64_s (f64.neg (f64.neg (f64.neg (f64.neg (local.get $f))))))
        \\  (i64.trunc_f64_s (f64.neg (f64.neg (f64.neg (local.get $f)))))
        \\  (i64.trunc_f64_s (f64.abs (f64.neg (f64.neg (f64.abs (f64.abs (local.get $f)))))))))
    , &.{-7}, &.{ -7, -7, 7, 7 });
}

test "SSA codegen: a loop branch sees the counter from before its update" {
    try expectRun(
        \\(module (memory 1) (func (export "run") (param $x i64) (result i64 i64 i64 i64)
        \\  (local $i i32) (local $old i32) (local $j i32) (local $q i64) (local $wide i64) (local $k i32)
        \\  (local $a i64) (local $b i64) (local $c i64) (local $d i64)
        \\  (local.set $i (i32.wrap_i64 (local.get $x)))
        \\  (loop $while
        \\    (local.set $old (local.get $i))
        \\    (local.set $a (i64.add (local.get $a) (i64.const 1)))
        \\    (local.set $i (i32.add (local.get $old) (i32.const -1)))
        \\    (br_if $while (local.get $old)))
        \\  (local.set $i (i32.wrap_i64 (local.get $x)))
        \\  (loop $outer
        \\    (local.set $old (local.get $i))
        \\    (local.set $j (i32.const 3))
        \\    (loop $inner
        \\      (local.set $b (i64.add (local.get $b) (i64.const 1)))
        \\      (br_if $inner (local.tee $j (i32.sub (local.get $j) (i32.const 1)))))
        \\    (local.set $i (i32.add (local.get $old) (i32.const -1)))
        \\    (br_if $outer (local.get $old)))
        \\  (local.set $q (local.get $x))
        \\  (loop $wide
        \\    (local.set $wide (local.get $q))
        \\    (local.set $c (i64.add (local.get $c) (i64.const 1)))
        \\    (local.set $q (i64.add (local.get $wide) (i64.const -1)))
        \\    (br_if $wide (i64.ne (local.get $wide) (i64.const 0))))
        \\  (block $done
        \\    (loop $table
        \\      (local.set $old (local.get $k))
        \\      (local.set $d (i64.add (local.get $d) (i64.const 1)))
        \\      (local.set $k (i32.add (local.get $old) (i32.const 1)))
        \\      (br_table $table $table $done (local.get $old))))
        \\  (local.get $a) (local.get $b) (local.get $c) (local.get $d)))
    , &.{5}, &.{ 6, 18, 6, 3 });
}

/// One chacha-style quarter round over the locals `$w{a}`..`$w{d}`.
fn quarterRound(comptime a: u8, comptime b: u8, comptime c: u8, comptime d: u8) []const u8 {
    return std.fmt.comptimePrint(
        \\(local.set $w{[a]d} (i64.add (local.get $w{[a]d}) (local.get $w{[b]d})))
        \\(local.set $w{[d]d} (i64.rotl (i64.xor (local.get $w{[d]d}) (local.get $w{[a]d})) (i64.const 16)))
        \\(local.set $w{[c]d} (i64.sub (local.get $w{[c]d}) (local.get $w{[d]d})))
        \\(local.set $w{[b]d} (i64.rotl (i64.xor (local.get $w{[b]d}) (local.get $w{[c]d})) (i64.const 12)))
        \\
    , .{ .a = a, .b = b, .c = c, .d = d });
}

test "SSA codegen: fourteen live words survive calls, division, memory.fill and branches" {
    // More values than registers, across everything that destroys registers:
    // rdx (division), every caller-saved register (a two-result call) and rdi
    // (a fill of unknown length).
    const words = 14;
    comptime var locals: []const u8 = "";
    comptime var load: []const u8 = "";
    comptime var hash: []const u8 = "";
    inline for (0..words) |i| {
        locals = locals ++ std.fmt.comptimePrint("(local $w{d} i64) ", .{i});
        load = load ++ std.fmt.comptimePrint("(local.set $w{d} (i64.load offset={d} (i32.const 0)))\n", .{ i, 64 + 8 * i });
        hash = hash ++ std.fmt.comptimePrint("(local.set $h (i64.add (i64.mul (local.get $h) (i64.const 31)) (local.get $w{d})))\n", .{i});
    }
    const rounds = comptime quarterRound(0, 4, 8, 12) ++ quarterRound(1, 5, 9, 13) ++
        quarterRound(2, 6, 10, 12) ++ quarterRound(3, 7, 11, 13);
    const wat =
        \\(module (memory 1)
        \\  (func $mix (param i64 i64 i64 i64 i64 i64 i64 i64) (result i64 i64)
        \\    (i64.xor (i64.add (local.get 0) (i64.rotl (local.get 7) (i64.const 7))) (i64.mul (local.get 3) (local.get 6)))
        \\    (i64.sub (i64.xor (local.get 1) (local.get 5)) (i64.add (local.get 2) (local.get 4))))
        \\  (func (export "run") (param $rounds i64) (result i64)
        \\    (local $h i64) (local $n i32) (local $p i32)
    ++ locals ++
        \\
        \\    (local.set $n (i32.wrap_i64 (local.get $rounds)))
        \\    (local.set $p (i32.const 64))
        \\    (loop $init
        \\      (i64.store (local.get $p) (i64.mul (i64.extend_i32_u (local.get $p)) (i64.const -7046029254386353131)))
        \\      (br_if $init (i32.lt_u (local.tee $p (i32.add (local.get $p) (i32.const 8))) (i32.const 256))))
        \\
    ++ load ++
        \\    (loop $l
        \\
    ++ rounds ++
        \\      (local.set $w4 (i64.add (local.get $w4) (i64.div_u (local.get $w5) (i64.or (local.get $w6) (i64.const 1)))))
        \\      (local.set $w7 (i64.xor (local.get $w7)
        \\        (i64.rem_s (local.get $w8) (i64.or (i64.and (local.get $w9) (i64.const 4094)) (i64.const 1)))))
        \\      (call $mix (local.get $w0) (local.get $w3) (local.get $w5) (local.get $w7)
        \\        (local.get $w9) (local.get $w11) (local.get $w12) (local.get $w13))
        \\      (local.set $w2) (local.set $w10)
        \\      (memory.fill (i32.add (i32.const 512) (i32.and (i32.wrap_i64 (local.get $w1)) (i32.const 63)))
        \\        (local.get $n) (i32.add (i32.const 65) (local.get $n)))
        \\      (local.set $w6 (i64.add (local.get $w6)
        \\        (i64.load offset=512 (i32.and (i32.wrap_i64 (local.get $w11)) (i32.const 120)))))
        \\      (if (i32.and (i32.wrap_i64 (local.get $w12)) (i32.const 1))
        \\        (then (local.set $w0 (i64.sub (local.get $w0) (local.get $w13))))
        \\        (else (local.set $w13 (select (local.get $w3) (local.get $w10) (i64.lt_s (local.get $w2) (local.get $w4))))))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\
    ++ hash ++
        \\    (local.get $h)))
    ;
    try expectRun(wat, &.{5}, &.{-6634225210362763094});
}

test "SSA codegen: values stay in registers across memory.fill and memory.copy" {
    // As many values as there are registers, across every length class of both
    // instructions, whose inline code uses integer and vector temporaries.
    const count = 13;
    // Longer and variable copies call out, and then nothing stays in a vector register.
    const without_calls = comptime blk: {
        var text: []const u8 = "";
        for ([_]u32{ 3, 9, 16, 31, 64, 96 }) |n| text = text ++ std.fmt.comptimePrint("(memory.copy (i32.const 64) (i32.const 70) (i32.const {d}))\n", .{n});
        for ([_]u32{ 3, 9, 16, 31, 64, 100, 128, 200, 300, 2100 }) |n| {
            text = text ++ std.fmt.comptimePrint(
                \\(memory.fill (i32.const 64) (local.get $n) (i32.const {[n]d}))
                \\(memory.fill (i32.const 64) (i32.const 7) (i32.add (local.get $n) (i32.const {[n]d})))
                \\
            , .{ .n = n });
        }
        break :blk text;
    };
    const with_calls = without_calls ++
        \\(memory.copy (i32.const 64) (i32.const 70) (i32.const 128))
        \\(memory.copy (local.get $n) (i32.const 100) (i32.add (local.get $n) (i32.const 20)))
        \\
    ;
    inline for (.{ without_calls, with_calls }) |ops| inline for (.{
        .{ "i64", "(i64.add (local.get $x) (i64.const {d}))", "i64.add", "(local.get $s)" },
        .{ "f64", "(f64.convert_i64_s (i64.add (local.get $x) (i64.const {d})))", "f64.add", "(i64.trunc_f64_s (local.get $s))" },
        .{ "v128", "(i64x2.splat (i64.add (local.get $x) (i64.const {d})))", "i64x2.add", "(i64x2.extract_lane 1 (local.get $s))" },
    }) |class| {
        const wat = comptime blk: {
            @setEvalBranchQuota(20_000);
            var locals: []const u8 = "";
            var before: []const u8 = "";
            var after: []const u8 = "";
            for (0..count) |i| {
                locals = locals ++ std.fmt.comptimePrint("(local $v{d} {s}) ", .{ i, class[0] });
                // The store keeps the value from being computed behind the operations.
                before = before ++ std.fmt.comptimePrint("(local.set $v{d} " ++ class[1] ++ ")\n({s}.store (i32.const {d}) (local.get $v{d}))\n", .{ i, 1 << i, class[0], 8192 + 16 * i, i });
                after = after ++ std.fmt.comptimePrint("(local.set $s ({s} (local.get $s) (local.get $v{d})))\n", .{ class[2], i });
            }
            break :blk "(module (memory 1) (func (export \"run\") (param $x i64) (result i64)\n" ++
                locals ++ "(local $s " ++ class[0] ++ ") (local $n i32)\n(local.set $n (i32.wrap_i64 (local.get $x)))\n" ++
                before ++ ops ++ after ++ class[3] ++ "))";
        };
        try expectRun(wat, &.{5}, &.{5 * count + (1 << count) - 1});
    };
}
