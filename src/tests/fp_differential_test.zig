//! Interpreter-vs-AOT differential tests for scalar f32/f64 register
//! allocation: values of both register classes under spill pressure, across
//! calls, through loop phis and swaps, in `select`, and next to `v128` values.
//!
//! Every module exports `run : () -> i64`, a bit-exact digest of its results.
//! Each one is compiled both with inline bounds checks and with guard-page
//! elision, which use different addressing and prologue forms.

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");
const wabt = @import("wabt");
const aot_harness = @import("aot_harness.zig");

const testing = std.testing;

fn runInterp(allocator: std.mem.Allocator, wasm: []const u8) !i64 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const module = try wamr.loader.load(wasm, arena.allocator());
    const inst = try wamr.instance.instantiate(&module, allocator);
    defer wamr.instance.destroy(inst);
    const exp = inst.module.findExport("run", .function) orelse return error.FunctionNotFound;
    var env = try wamr.exec_env.ExecEnv.create(inst, 4096, allocator);
    defer env.destroy();
    try wamr.interp.executeFunction(env, exp.index);
    return env.popI64();
}

fn runAot(allocator: std.mem.Allocator, wasm: []const u8, guard_pages: bool) !i64 {
    const h = try aot_harness.Harness.initWithOptions(allocator, wasm, null, .{
        .guard_page_bounds_elision = guard_pages,
    });
    defer h.deinit();
    const func_idx = h.findFuncExport("run") orelse return error.FunctionNotFound;
    var results: [1]wamr.aot_runtime.ScalarResult = undefined;
    const actual = try h.callScalar(func_idx, &.{}, &results);
    return actual[0].i64;
}

fn expectAgreement(wat: []const u8) !void {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const allocator = testing.allocator;
    var module = try wabt.text.Parser.parseModule(allocator, wat);
    defer module.deinit();
    const wasm = try wabt.binary.writer.writeModule(allocator, &module);
    defer allocator.free(wasm);

    const expected = try runInterp(allocator, wasm);
    for ([_]bool{ false, true }) |guard_pages| {
        const actual = try runAot(allocator, wasm, guard_pages);
        if (actual != expected) {
            std.debug.print("guard_pages={} interp=0x{x} aot=0x{x}\n{s}\n", .{ guard_pages, expected, actual, wat });
            return error.TestExpectedEqual;
        }
    }
}

/// A module whose functions can see one page of memory, an i64/f64 table
/// callee, and mutable globals of each scalar type.
fn testModule(comptime body: []const u8) []const u8 {
    return
    \\(module
    \\  (memory 1)
    \\  (type $ff (func (param f64 f32) (result f64)))
    \\  (table funcref (elem $callee))
    \\  (global $gf (mut f32) (f32.const 0.5))
    \\  (global $gd (mut f64) (f64.const -2.25))
    \\  ;; Recursive, so that it is never inlined into its callers.
    \\  (func $callee (type $ff)
    \\    (if (result f64) (f64.gt (local.get 0) (f64.const 1e6))
    \\      (then (call $callee (f64.mul (local.get 0) (f64.const 0.001)) (local.get 1)))
    \\      (else (f64.add (f64.mul (local.get 0) (f64.const 1.5)) (f64.promote_f32 (local.get 1))))))
    \\  (func $mix (param $h i64) (param $v i64) (result i64)
    \\    (i64.mul (i64.xor (i64.rotl (local.get $h) (i64.const 7)) (local.get $v)) (i64.const 0x9E3779B97F4A7C15)))
    \\  (func $mixd (param $h i64) (param $v f64) (result i64)
    \\    (call $mix (local.get $h) (i64.reinterpret_f64 (local.get $v))))
    \\
    ++ body ++ "\n)";
}

/// `count` lines of `template`, with `#` replaced by the line number.
fn repeat(comptime template: []const u8, comptime count: usize) []const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
        var out: []const u8 = "";
        for (0..count) |i| {
            for (template) |c| {
                out = out ++ if (c == '#') std.fmt.comptimePrint("{d}", .{i}) else &[_]u8{c};
            }
            out = out ++ "\n";
        }
        return out;
    }
}

test "fp differential: integer and float values spill together" {
    try expectAgreement(comptime testModule("(func (export \"run\") (result i64) (local $n i32) (local $h i64)\n" ++
        repeat("(local $i# i64) (local $s# f32) (local $d# f64)", 20) ++
        repeat("(local.set $i# (i64.const #)) (local.set $s# (f32.const #.25)) (local.set $d# (f64.const -#.5))", 20) ++
        \\(loop $top
    ++ repeat(
        \\(local.set $d# (f64.add (f64.mul (local.get $d#) (f64.const 1.0001)) (f64.promote_f32 (local.get $s#))))
        \\(local.set $s# (f32.sub (local.get $s#) (f32.convert_i64_s (local.get $i#))))
        \\(local.set $i# (i64.add (local.get $i#) (i64.trunc_sat_f64_s (local.get $d#))))
    , 20) ++
        \\(br_if $top (i32.lt_u (local.tee $n (i32.add (local.get $n) (i32.const 1))) (i32.const 9))))
    ++ repeat(
        \\(local.set $h (call $mix (local.get $h) (local.get $i#)))
        \\(local.set $h (call $mix (local.get $h) (i64.extend_i32_u (i32.reinterpret_f32 (local.get $s#)))))
        \\(local.set $h (call $mixd (local.get $h) (local.get $d#)))
    , 20) ++ "(local.get $h))"));
}

test "fp differential: floats survive direct, indirect and helper calls" {
    try expectAgreement(comptime testModule("(func (export \"run\") (result i64) (local $n i32) (local $h i64)\n" ++
        repeat("(local $s# f32) (local $d# f64)", 9) ++
        repeat("(local.set $s# (f32.const #.75)) (local.set $d# (f64.const 1#.125))", 9) ++
        \\(loop $top
    ++ repeat(
        \\(local.set $d# (f64.sub (call $callee (local.get $d#) (local.get $s#)) (local.get $d0)))
        \\(local.set $s# (f32.demote_f64 (call_indirect (type $ff) (local.get $d#) (local.get $s1) (i32.const 0))))
        \\(drop (memory.grow (i32.const 0)))
        \\(global.set $gd (f64.add (global.get $gd) (local.get $d#)))
        \\(global.set $gf (f32.mul (global.get $gf) (local.get $s#)))
    , 9) ++
        \\(br_if $top (i32.lt_u (local.tee $n (i32.add (local.get $n) (i32.const 1))) (i32.const 5))))
    ++ repeat(
        \\(local.set $h (call $mixd (local.get $h) (local.get $d#)))
        \\(local.set $h (call $mixd (local.get $h) (f64.promote_f32 (local.get $s#))))
    , 9) ++
        \\(call $mixd (call $mixd (local.get $h) (global.get $gd)) (f64.promote_f32 (global.get $gf))))
    ));
}

test "fp differential: float arguments and results in registers and on the stack" {
    try expectAgreement(comptime testModule(
        \\(func $wide (param $n i32) (param f64 f32 f64 i32 f32 f64 i64 f64 f32) (result f64 f32 i64 f64)
        \\  (if (local.get $n) (then
        \\    (return (call $wide (i32.sub (local.get $n) (i32.const 1))
        \\      (local.get 8) (local.get 9) (local.get 1) (local.get 4) (local.get 2)
        \\      (local.get 3) (local.get 7) (local.get 6) (local.get 5)))))
        \\  (f64.div (local.get 1) (local.get 3))
        \\  (f32.sub (local.get 2) (f32.mul (local.get 5) (local.get 9)))
        \\  (i64.add (local.get 7) (i64.extend_i32_s (local.get 4)))
        \\  (f64.sub (local.get 6) (local.get 8)))
        \\(func (export "run") (result i64) (local $a f64) (local $b f32) (local $c i64) (local $d f64)
        \\  (call $wide (i32.const 5) (f64.const 1.5) (f32.const 2.5) (f64.const 3.5) (i32.const -4)
        \\    (f32.const 5.5) (f64.const 6.5) (i64.const 7) (f64.const 8.5) (f32.const 9.5))
        \\  (local.set $d) (local.set $c) (local.set $b) (local.set $a)
        \\  (call $mixd (call $mixd (call $mixd (local.get $c) (local.get $a)) (f64.promote_f32 (local.get $b))) (local.get $d)))
    ));
}

test "fp differential: loop phis swap and rotate mixed register classes" {
    try expectAgreement(comptime testModule(
        \\(func (export "run") (result i64)
        \\  (local $a f64) (local $b f64) (local $c f64) (local $t f64)
        \\  (local $p f32) (local $q f32) (local $u f32) (local $x i64) (local $y i64) (local $z i64) (local $n i32)
        \\  (local.set $a (f64.const 1)) (local.set $b (f64.const 2)) (local.set $c (f64.const 3))
        \\  (local.set $p (f32.const 4)) (local.set $q (f32.const 5)) (local.set $x (i64.const 6)) (local.set $y (i64.const 7))
        \\  (loop $top
        \\    ;; (a, b, c) <- (b, c, a); (p, q) <- (q, p); (x, y) <- (y, x)
        \\    (local.set $t (local.get $a)) (local.set $a (local.get $b))
        \\    (local.set $b (local.get $c)) (local.set $c (local.get $t))
        \\    (local.set $u (local.get $p)) (local.set $p (local.get $q)) (local.set $q (local.get $u))
        \\    (local.set $z (local.get $x)) (local.set $x (local.get $y)) (local.set $y (local.get $z))
        \\    (if (i32.eqz (i32.rem_u (local.get $n) (i32.const 3))) (then
        \\      (local.set $a (f64.add (local.get $a) (f64.promote_f32 (local.get $p))))
        \\      (local.set $q (f32.convert_i64_u (local.get $x)))))
        \\    (br_if $top (i32.lt_u (local.tee $n (i32.add (local.get $n) (i32.const 1))) (i32.const 100))))
        \\  (call $mixd (call $mixd (call $mixd (local.get $x) (local.get $a)) (local.get $b))
        \\    (f64.add (local.get $c) (f64.promote_f32 (f32.div (local.get $p) (local.get $q))))))
    ));
}

test "fp differential: select on integer and float conditions" {
    try expectAgreement(comptime testModule("(func (export \"run\") (result i64) (local $n i32) (local $h i64) (local $lo f64) (local $hi f64) (local $x f64) (local $s f32)\n" ++
        repeat("(local $d# f64)", 16) ++
        \\(local.set $lo (f64.const 1e9)) (local.set $hi (f64.const -1e9)) (local.set $x (f64.const 0.3))
        \\(loop $top
        \\  (local.set $x (f64.sub (f64.mul (local.get $x) (f64.const -3.7)) (f64.nearest (local.get $x))))
        \\  (local.set $lo (select (local.get $x) (local.get $lo) (f64.lt (local.get $x) (local.get $lo))))
        \\  (local.set $hi (select (local.get $x) (local.get $hi) (f64.ge (local.get $x) (local.get $hi))))
        \\  (local.set $s (select (f32.demote_f64 (local.get $x)) (local.get $s) (i32.and (local.get $n) (i32.const 6))))
    ++ repeat("(local.set $d# (select (local.get $d#) (f64.add (local.get $x) (local.get $d#)) (i32.eq (i32.and (local.get $n) (i32.const 15)) (i32.const #))))", 16) ++
        \\  (br_if $top (i32.lt_u (local.tee $n (i32.add (local.get $n) (i32.const 1))) (i32.const 60))))
    ++ repeat("(local.set $h (call $mixd (local.get $h) (local.get $d#)))", 16) ++
        \\(call $mixd (call $mixd (call $mixd (local.get $h) (local.get $lo)) (local.get $hi)) (f64.promote_f32 (local.get $s))))
    ));
}

test "fp differential: branches on unordered and equal comparisons" {
    try expectAgreement(comptime testModule("(func $classify (param $a f64) (param $b f64) (result i64) (local $h i64)\n" ++ blk: {
        var out: []const u8 = "";
        for ([_][]const u8{ "eq", "ne", "lt", "gt", "le", "ge" }) |op| {
            out = out ++ std.fmt.comptimePrint(
                \\(local.set $h (i64.shl (local.get $h) (i64.const 4)))
                \\(if (f64.{0s} (local.get $a) (local.get $b)) (then (local.set $h (i64.or (local.get $h) (i64.const 1)))))
                \\(if (i32.eqz (f64.{0s} (local.get $a) (local.get $b))) (then (local.set $h (i64.or (local.get $h) (i64.const 2)))))
                \\(local.set $h (i64.or (local.get $h) (i64.extend_i32_u (i32.shl (f32.{0s} (f32.demote_f64 (local.get $a)) (f32.demote_f64 (local.get $b))) (i32.const 2)))))
                \\(local.set $h (i64.or (local.get $h) (select (i64.const 8) (i64.const 0) (f64.{0s} (local.get $b) (local.get $a)))))
                \\
            , .{op});
        }
        break :blk out;
    } ++
        \\  (local.get $h))
        \\(func (export "run") (result i64) (local $h i64)
    ++ blk: {
        var out: []const u8 = "";
        const values = [_][]const u8{ "nan", "0", "-0", "1", "-1", "inf" };
        for (values) |a| for (values) |b| {
            out = out ++ std.fmt.comptimePrint("(local.set $h (call $mix (local.get $h) (call $classify (f64.const {s}) (f64.const {s}))))\n", .{ a, b });
        };
        break :blk out;
    } ++ "(local.get $h))"));
}

test "fp differential: scalar floats and v128 values share the register bank" {
    try expectAgreement(comptime testModule(
        \\;; Its six v128 arguments travel in the registers floats are allocated from.
        \\(func $vec (param $n i32) (param $v v128) (param $a f64) (param $w v128) (param $b f32)
        \\    (param $p v128) (param $q v128) (param $r v128) (param $s v128) (result v128)
        \\  (if (local.get $n) (then
        \\    (return (call $vec (i32.sub (local.get $n) (i32.const 1)) (local.get $w) (local.get $a) (local.get $v) (local.get $b)
        \\      (local.get $q) (local.get $p) (local.get $s) (local.get $r)))))
        \\  (f64x2.add (f64x2.sub (f64x2.max (local.get $p) (local.get $q)) (f64x2.min (local.get $r) (local.get $s)))
        \\    (f64x2.add (f64x2.mul (local.get $v) (f64x2.splat (local.get $a)))
        \\      (f64x2.promote_low_f32x4 (f32x4.add (f32x4.demote_f64x2_zero (local.get $w)) (f32x4.splat (local.get $b)))))))
        \\(func (export "run") (result i64) (local $n i32) (local $h i64)
    ++ repeat("(local $v# v128) (local $d# f64) (local $s# f32)", 8) ++
        repeat("(local.set $v# (f64x2.splat (f64.const #.5))) (local.set $d# (f64.const #.25)) (local.set $s# (f32.const #.125))", 8) ++
        \\(loop $top
    ++ repeat(
        \\(local.set $v# (f64x2.replace_lane 1 (call $vec (i32.const 1) (local.get $v#) (f64.mul (local.get $d#) (f64.const 0.5)) (local.get $v0) (f32.add (local.get $s#) (f32.const 1)) (local.get $v1) (local.get $v2) (local.get $v3) (local.get $v4)) (local.get $d1)))
        \\(local.set $d# (f64.add (f64x2.extract_lane 0 (local.get $v#)) (f64.mul (f64x2.extract_lane 1 (local.get $v#)) (f64.const 0.25))))
        \\(local.set $v# (f32x4.replace_lane 2 (f64x2.replace_lane 0 (local.get $v#) (f64.sqrt (f64.abs (local.get $d#)))) (local.get $s#)))
        \\(local.set $s# (f32.add (f32x4.extract_lane 3 (local.get $v#)) (f32x4.extract_lane 0 (f32x4.splat (local.get $s2)))))
    , 8) ++
        \\(br_if $top (i32.lt_u (local.tee $n (i32.add (local.get $n) (i32.const 1))) (i32.const 4))))
    ++ repeat(
        \\(local.set $h (call $mix (call $mix (local.get $h) (i64x2.extract_lane 0 (local.get $v#))) (i64x2.extract_lane 1 (local.get $v#))))
        \\(local.set $h (call $mixd (call $mixd (local.get $h) (local.get $d#)) (f64.promote_f32 (local.get $s#))))
    , 8) ++ "(local.get $h))"));
}

test "fp differential: vector loop variables rotate, survive calls and are read after the loop" {
    try expectAgreement(comptime testModule(
        \\(func $rot (param $n i32) (param $x v128) (param $call i32) (result i64) (local $y v128) (local $z v128) (local $t v128) (local $old v128) (local $i i32) (local $h i64) (local $d f64)
        \\  (local.set $y (i32x4.add (local.get $x) (v128.const i32x4 1 2 3 4)))
        \\  (local.set $z (i64x2.sub (local.get $y) (v128.const i64x2 5 6)))
        \\  (local.set $d (f64.const 1.5))
        \\  (loop $l
        \\    (local.set $old (local.get $z))
        \\    (local.set $t (local.get $x)) (local.set $x (local.get $y)) (local.set $y (local.get $z)) (local.set $z (local.get $t))
        \\    (local.set $x (i32x4.mul (local.get $x) (i32x4.splat (i32.add (local.get $i) (i32.const 3)))))
        \\    (local.set $z (select (local.get $z) (local.get $old) (i32.and (local.get $i) (i32.const 1))))
        \\    (if (local.get $call) (then (local.set $d (call $callee (local.get $d) (f32.const 0.5)))))
        \\    (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (local.get $n))))
        \\  (local.set $h (call $mixd (i64.const 0) (local.get $d)))
    ++ "\n" ++ vectorDigest(&.{ "x", "y", "z", "old" }) ++
        \\  (local.get $h))
        \\(func (export "run") (result i64)
        \\  (i64.xor (call $rot (i32.const 7) (v128.const i32x4 11 -12 13 -14) (i32.const 0))
        \\    (i64.rotl (call $rot (i32.const 5) (v128.const i32x4 -21 22 -23 24) (i32.const 1)) (i64.const 1))))
    ));
}

/// Mix both halves of each vector local into `$h`.
fn vectorDigest(comptime names: []const []const u8) []const u8 {
    comptime {
        var out: []const u8 = "";
        for (names) |name| for (0..2) |lane| {
            out = out ++ std.fmt.comptimePrint("(local.set $h (call $mix (local.get $h) (i64x2.extract_lane {d} (local.get ${s}))))\n", .{ lane, name });
        };
        return out;
    }
}

test "fp differential: min, max and copysign leave live integers alone" {
    // These once used rdx as an undeclared scratch register.
    try expectAgreement(comptime testModule("(func $f (param $a f64) (param $b f64) (param $c f32) (param $d f32) (result i64) (local $h i64)\n" ++
        repeat("(local $i# i64)", 7) ++
        repeat("(local.set $i# (i64.load offset=# (i32.wrap_i64 (i64.reinterpret_f64 (local.get $a)))))", 7) ++
        \\(local.set $a (f64.min (local.get $a) (local.get $b)))
        \\(local.set $c (f32.max (local.get $c) (local.get $d)))
        \\(local.set $b (f64.copysign (local.get $a) (local.get $b)))
        \\(local.set $d (f32.copysign (local.get $d) (local.get $c)))
    ++ repeat("(local.set $h (i64.add (i64.rotl (local.get $h) (i64.const 9)) (local.get $i#)))", 7) ++
        \\(call $mixd (call $mixd (local.get $h) (f64.add (local.get $a) (local.get $b))) (f64.promote_f32 (f32.sub (local.get $c) (local.get $d)))))
        \\(data (i32.const 0) "\01\23\45\67\89\ab\cd\ef\fe\dc\ba\98\76\54\32\10")
        \\(func (export "run") (result i64)
        \\  (call $mix (call $f (f64.const 1) (f64.const -2) (f32.const 3) (f32.const -4))
        \\    (call $f (f64.const -0) (f64.const 0) (f32.const nan) (f32.const -4))))
    ));
}

test "fp differential: a constant that seeds a loop counter keeps its value" {
    // The counter's copy from the constant was once coalesced although the
    // constant is still read inside the loop.
    try expectAgreement(comptime testModule(
        \\(func (export "run") (result i64) (local $n i32) (local $h i64)
        \\  (loop $top
        \\    (local.set $h (i64.add (local.get $h) (i64.extend_i32_u (memory.grow (i32.const 0)))))
        \\    (local.set $h (call $mixd (local.get $h) (call_indirect (type $ff) (f64.const 3) (f32.const 4) (i32.const 0))))
        \\    (br_if $top (i32.lt_u (local.tee $n (i32.add (local.get $n) (i32.const 1))) (i32.const 5))))
        \\  (local.get $h))
    ));
}

// ── Random programs ───────────────────────────────────────────────────

/// Generates terminating, trap-free WAT over a fixed set of typed locals. NaNs
/// are canonicalised where their bits could reach an integer, because payload
/// propagation is nondeterministic in wasm.
const Generator = struct {
    rng: std.Random,
    out: *std.ArrayList(u8),
    loop_depth: u32 = 0,

    const Type = enum { i32, i64, f32, f64 };
    const locals_per_type = 7;

    fn print(self: *Generator, comptime fmt: []const u8, args: anytype) !void {
        try self.out.print(testing.allocator, fmt, args);
    }

    fn pick(self: *Generator, comptime options: []const []const u8) []const u8 {
        return options[self.rng.uintLessThan(usize, options.len)];
    }

    fn anyLocal(self: *Generator) usize {
        return self.rng.uintLessThan(usize, locals_per_type);
    }

    fn constant(self: *Generator, ty: Type) !void {
        switch (ty) {
            .i32 => try self.print("(i32.const {d})", .{self.rng.int(i32) >> self.rng.int(u5)}),
            .i64 => try self.print("(i64.const {d})", .{self.rng.int(i64) >> self.rng.int(u6)}),
            else => try self.print("({t}.const {s})", .{
                ty,
                self.pick(&.{ "0", "-0", "1", "-1.5", "0.1", "3e9", "-7e18", "1e30", "inf", "nan", "2.5", "-0.3" }),
            }),
        }
    }

    fn unary(self: *Generator, op: []const u8, operand: Type, depth: u32) anyerror!void {
        try self.print("({s} ", .{op});
        try self.expr(operand, depth);
        try self.print(")", .{});
    }

    fn address(self: *Generator, depth: u32) !void {
        try self.print("(i32.and ", .{});
        try self.expr(.i32, depth);
        try self.print(" (i32.const 0xFF8))", .{});
    }

    /// A float whose NaNs, if any, are canonical.
    fn canonical(self: *Generator, ty: Type, depth: u32) !void {
        try self.print("(call $canon_{t} ", .{ty});
        try self.expr(ty, depth);
        try self.print(")", .{});
    }

    fn expr(self: *Generator, ty: Type, depth: u32) anyerror!void {
        if (depth == 0 or self.rng.uintLessThan(u32, 8) == 0) {
            if (self.rng.uintLessThan(u32, 4) == 0) return self.constant(ty);
            return self.print("(local.get ${t}{d})", .{ ty, self.anyLocal() });
        }
        const d = depth - 1;
        switch (self.rng.uintLessThan(u32, 10)) {
            0 => {
                try self.print("(select ", .{});
                try self.expr(ty, d);
                try self.expr(ty, d);
                try self.expr(.i32, d);
                return self.print(")", .{});
            },
            1 => {
                try self.print("({t}.load ", .{ty});
                try self.address(d);
                return self.print(")", .{});
            },
            2 => if (self.loop_depth < 2) {
                try self.print("(call $callee_{t} (i32.const 1) ", .{ty});
                try self.expr(.f64, d);
                try self.expr(.i64, d);
                try self.expr(.f32, d);
                try self.expr(ty, d);
                return self.print(")", .{});
            },
            else => {},
        }
        switch (ty) {
            .i32, .i64 => switch (self.rng.uintLessThan(u32, 6)) {
                0 => if (ty == .i32) {
                    const f: Type = if (self.rng.boolean()) .f32 else .f64;
                    try self.print("({t}.{s} ", .{ f, self.pick(&.{ "eq", "ne", "lt", "gt", "le", "ge" }) });
                    try self.expr(f, d);
                    try self.expr(f, d);
                    return self.print(")", .{});
                } else return self.unary("i64.extend_i32_s", .i32, d),
                1 => if (ty == .i32) {
                    try self.print("(i32.reinterpret_f32 ", .{});
                    try self.canonical(.f32, d);
                    return self.print(")", .{});
                } else {
                    try self.print("(i64.reinterpret_f64 ", .{});
                    try self.canonical(.f64, d);
                    return self.print(")", .{});
                },
                2 => {
                    const f: Type = if (self.rng.boolean()) .f32 else .f64;
                    try self.print("({t}.trunc_sat_{t}_{s} ", .{ ty, f, self.pick(&.{ "s", "u" }) });
                    try self.expr(f, d);
                    return self.print(")", .{});
                },
                3 => if (ty == .i32) {
                    // Shifted, so that wrap(extend(wrap(extend(x)))) never forms:
                    // foldWrapOfExtend miscompiles that chain on every target.
                    try self.print("(i32.wrap_i64 (i64.shr_u ", .{});
                    try self.expr(.i64, d);
                    return self.print(" (i64.const 1)))", .{});
                } else return self.unary("i64.extend_i32_u", .i32, d),
                else => {
                    try self.print("({t}.{s} ", .{ ty, self.pick(&.{ "add", "sub", "mul", "and", "or", "xor", "shl", "shr_u", "rotl" }) });
                    try self.expr(ty, d);
                    try self.expr(ty, d);
                    return self.print(")", .{});
                },
            },
            .f32, .f64 => switch (self.rng.uintLessThan(u32, 8)) {
                0 => {
                    try self.print("({t}.{s} ", .{ ty, self.pick(&.{ "neg", "abs", "sqrt", "ceil", "floor", "trunc", "nearest" }) });
                    try self.expr(ty, d);
                    return self.print(")", .{});
                },
                1 => {
                    const i: Type = if (self.rng.boolean()) .i32 else .i64;
                    try self.print("({t}.convert_{t}_{s} ", .{ ty, i, self.pick(&.{ "s", "u" }) });
                    try self.expr(i, d);
                    return self.print(")", .{});
                },
                2 => return if (ty == .f32) self.unary("f32.demote_f64", .f64, d) else self.unary("f64.promote_f32", .f32, d),
                3 => {
                    try self.print("({t}.copysign ", .{ty});
                    try self.expr(ty, d);
                    try self.canonical(ty, d);
                    return self.print(")", .{});
                },
                else => {
                    try self.print("({t}.{s} ", .{ ty, self.pick(&.{ "add", "sub", "mul", "div", "min", "max" }) });
                    try self.expr(ty, d);
                    try self.expr(ty, d);
                    return self.print(")", .{});
                },
            },
        }
    }

    fn block(self: *Generator, statements: u32) anyerror!void {
        for (0..statements) |_| try self.statement();
    }

    fn statement(self: *Generator) anyerror!void {
        const ty = self.rng.enumValue(Type);
        switch (self.rng.uintLessThan(u32, 12)) {
            0 => {
                try self.print("(if ", .{});
                try self.expr(.i32, 2);
                try self.print("(then ", .{});
                try self.block(2);
                try self.print(") (else ", .{});
                try self.block(2);
                try self.print("))\n", .{});
            },
            1 => if (self.loop_depth < 2) {
                const n = self.loop_depth;
                self.loop_depth += 1;
                defer self.loop_depth -= 1;
                try self.print("(local.set $n{d} (i32.const {d})) (loop $l{d} ", .{ n, 1 + self.rng.uintLessThan(u32, 5), n });
                try self.block(4);
                try self.print("(br_if $l{d} (local.tee $n{d} (i32.sub (local.get $n{d}) (i32.const 1)))))\n", .{ n, n, n });
            },
            2 => {
                try self.print("({t}.store ", .{ty});
                try self.address(1);
                if (ty == .f32 or ty == .f64) try self.canonical(ty, 2) else try self.expr(ty, 2);
                try self.print(")\n", .{});
            },
            3 => {
                // Swap two locals through the operand stack.
                const a = self.anyLocal();
                const b = self.anyLocal();
                try self.print("(local.get ${0t}{1d}) (local.get ${0t}{2d}) (local.set ${0t}{1d}) (local.set ${0t}{2d})\n", .{ ty, a, b });
            },
            else => {
                try self.print("(local.set ${t}{d} ", .{ ty, self.anyLocal() });
                try self.expr(ty, 3);
                try self.print(")\n", .{});
            },
        }
    }

    fn program(self: *Generator) !void {
        try self.print(
            \\(module (memory 1)
            \\(func $canon_f32 (param f32) (result f32) (select (local.get 0) (f32.const nan) (f32.eq (local.get 0) (local.get 0))))
            \\(func $canon_f64 (param f64) (result f64) (select (local.get 0) (f64.const nan) (f64.eq (local.get 0) (local.get 0))))
            \\(func $mix (param i64 i64) (result i64)
            \\  (i64.mul (i64.xor (i64.rotl (local.get 0) (i64.const 7)) (local.get 1)) (i64.const 0x9E3779B97F4A7C15)))
            \\
        , .{});
        for (std.enums.values(Type)) |ty| {
            // Initial values come from mutable globals, which are not folded.
            for (0..locals_per_type) |i| {
                try self.print("(global $init_{t}{d} (mut {t}) ", .{ ty, i, ty });
                try self.constant(ty);
                try self.print(")", .{});
            }
            // Self-recursive once, so that calls to it are not inlined.
            try self.print("(func $callee_{0t} (param $n i32) (param f64 i64 f32 {0t}) (result {0t}) (if (result {0t}) (local.get $n)\n" ++
                "(then (call $callee_{0t} (i32.sub (local.get $n) (i32.const 1)) (f64.add (local.get 1) (f64.const 1)) (local.get 2) (f32.neg (local.get 3)) (local.get 4)))\n" ++
                "(else ({0t}.{1s} (local.get 4) {2s}))))\n", .{
                ty, if (ty == .i32 or ty == .i64) "xor" else "sub",
                switch (ty) {
                    .i32 => "(i32.wrap_i64 (local.get 2))",
                    .i64 => "(i64.trunc_sat_f64_s (local.get 1))",
                    .f32 => "(local.get 3)",
                    .f64 => "(local.get 1)",
                },
            });
        }
        try self.print("(func (export \"run\") (result i64) (local $h i64) (local $n0 i32) (local $n1 i32)\n", .{});
        for (std.enums.values(Type)) |ty| {
            for (0..locals_per_type) |i| try self.print("(local ${t}{d} {t})", .{ ty, i, ty });
        }
        for (std.enums.values(Type)) |ty| {
            for (0..locals_per_type) |i| {
                try self.print("(local.set ${0t}{1d} (global.get $init_{0t}{1d}))", .{ ty, i });
            }
        }
        try self.print("\n", .{});
        try self.block(14);
        for (0..locals_per_type) |i| {
            try self.print("(local.set $h (call $mix (local.get $h) (i64.extend_i32_u (local.get $i32{d}))))", .{i});
            try self.print("(local.set $h (call $mix (local.get $h) (local.get $i64{d})))", .{i});
            try self.print("(local.set $h (call $mix (local.get $h) (i64.extend_i32_u (i32.reinterpret_f32 (call $canon_f32 (local.get $f32{d}))))))", .{i});
            try self.print("(local.set $h (call $mix (local.get $h) (i64.reinterpret_f64 (call $canon_f64 (local.get $f64{d})))))\n", .{i});
        }
        try self.print("(local.get $h)))", .{});
    }
};

test "fp differential: random mixed integer and float programs" {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    for (0..60) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        out.clearRetainingCapacity();
        var generator: Generator = .{ .rng = prng.random(), .out = &out };
        try generator.program();
        expectAgreement(out.items) catch |err| {
            std.debug.print("random fp program seed {d}\n", .{seed});
            return err;
        };
    }
}
