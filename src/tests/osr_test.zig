//! On-stack replacement (OSR) tests for the x86-64 tiered JIT.
//!
//! `OsrMode.force` blocks a baseline loop header until its variant is compiled,
//! and the tier threshold selects at which header visit that happens, so every
//! transfer here is deterministic. Each case runs over a range of thresholds to
//! enter different loops at different points of their iteration space, and is
//! compared bit for bit against the interpreter.

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");
const wabt = @import("wabt");
const program_gen = @import("osr_program_gen.zig");

const aot_loader = wamr.aot_loader;
const aot_runtime = wamr.aot_runtime;
const aot_compile = wamr.component_aot_compile;
const jit_tiering = wamr.component_jit_tiering;
const types = wamr.types;

const supported = builtin.cpu.arch == .x86_64;
const gpa = std.testing.allocator;

fn assemble(wat: []const u8) ![]u8 {
    return assembleIn(gpa, wat);
}

fn assembleIn(allocator: std.mem.Allocator, wat: []const u8) ![]u8 {
    var module = try wabt.text.Parser.parseModule(allocator, wat);
    defer module.deinit();
    return wabt.binary.writer.writeModule(allocator, &module);
}

const Run = struct {
    cwasm: []u8,
    module: *aot_loader.AotModule,
    inst: *aot_runtime.AotInstance,

    fn init(wasm: []const u8, threshold: i32, osr: jit_tiering.OsrMode, compile_opts: aot_compile.PrecompileOptions) !Run {
        var opts = compile_opts;
        opts.jit_tier = .tiered;
        opts.osr = osr;
        const cwasm = try aot_compile.compileCoreWasm(gpa, wasm, opts);
        errdefer gpa.free(cwasm);
        const module = try gpa.create(aot_loader.AotModule);
        errdefer gpa.destroy(module);
        module.* = try aot_loader.load(cwasm, gpa);
        errdefer aot_loader.unload(module, gpa);
        const inst = try aot_runtime.instantiate(module, gpa);
        errdefer aot_runtime.destroy(inst);
        try aot_runtime.mapCodeExecutable(inst);
        try jit_tiering.attachTiering(inst, wasm, .{ .tier1_threshold = threshold, .osr = osr, .borrow_wasm_bytes = true }, gpa);
        return .{ .cwasm = cwasm, .module = module, .inst = inst };
    }

    fn deinit(self: *Run) void {
        aot_runtime.destroy(self.inst);
        aot_loader.unload(self.module, gpa);
        gpa.destroy(self.module);
        gpa.free(self.cwasm);
    }

    fn transfers(self: *const Run) u32 {
        return self.inst.tiering.osr.transfers.load(.acquire);
    }
};

const max_results = 16;

/// Results as raw bits, or null for a trap.
const Outcome = ?[max_results]u64;

fn interpret(wasm: []const u8, name: []const u8, args: []const types.Value) !Outcome {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const module = try wamr.loader.load(wasm, arena.allocator());
    const inst = try wamr.instance.instantiate(&module, arena.allocator());
    const exp = module.findExport(name, .function) orelse return error.ExportNotFound;
    const env = try wamr.exec_env.ExecEnv.create(inst, 65536, arena.allocator());
    for (args) |arg| try env.push(arg);
    wamr.interp.executeFunction(env, exp.index) catch return null;
    const results = module.getFuncType(exp.index).?.results;
    var out: [max_results]u64 = @splat(0);
    var i = results.len;
    while (i > 0) {
        i -= 1;
        out[i] = switch (try env.pop()) {
            .i32 => |v| @as(u32, @bitCast(v)),
            .i64 => |v| @bitCast(v),
            .f32 => |v| @as(u32, @bitCast(v)),
            .f64 => |v| @bitCast(v),
            else => return error.UnsupportedResult,
        };
    }
    return out;
}

fn execute(inst: *aot_runtime.AotInstance, wasm: []const u8, name: []const u8, args: []const types.Value) !Outcome {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const module = try wamr.loader.load(wasm, arena.allocator());
    const exp = module.findExport(name, .function) orelse return error.ExportNotFound;
    const ft = module.getFuncType(exp.index).?;
    var raw: [max_results]aot_runtime.ScalarResult = undefined;
    const results = aot_runtime.callFuncScalar(inst, exp.index, ft.params, ft.results, args, &raw) catch |err| switch (err) {
        error.WasmTrap => return null,
        else => return err,
    };
    var out: [max_results]u64 = @splat(0);
    for (out[0..results.len], results) |*o, r| o.* = switch (r) {
        .i32 => |v| @as(u32, @bitCast(v)),
        .i64 => |v| @bitCast(v),
        .f32 => |v| @as(u32, @bitCast(v)),
        .f64 => |v| @bitCast(v),
        else => return error.UnsupportedResult,
    };
    return out;
}

const thresholds = [_]i32{ 1, 2, 3, 4, 5, 7, 11, 16, 23 };

/// Compare OSR against the interpreter at every threshold. Each threshold gets
/// a fresh instance: transfers are per header visit, not per call.
fn expectOsrMatches(wat: []const u8, name: []const u8, args: []const types.Value) !void {
    const wasm = try assemble(wat);
    defer gpa.free(wasm);
    const expected = try interpret(wasm, name, args);
    for (thresholds) |threshold| {
        var run = try Run.init(wasm, threshold, .force, .{});
        defer run.deinit();
        const actual = try execute(run.inst, wasm, name, args);
        errdefer std.debug.print("{s}: threshold {d}\n", .{ name, threshold });
        try std.testing.expectEqual(expected, actual);
        try std.testing.expectEqual(@as(u32, 0), run.inst.tiering.osr.failed.load(.acquire));
        // Every case visits well over the smaller thresholds' loop headers.
        if (threshold <= 5) try std.testing.expect(run.transfers() > 0);
    }
}

test "OSR transfers every local value type" {
    if (comptime !supported) return error.SkipZigTest;
    // Six integer argument registers minus the VmCtx: most locals here travel on
    // the stack. NaN payloads and sign bits must survive, and an i32 whose slot
    // is reused must arrive zero-extended (it indexes memory after transfer).
    try expectOsrMatches(
        \\(module
        \\  (memory 1)
        \\  (table 3 funcref)
        \\  (elem (i32.const 0) $inc $dbl)
        \\  (type $u (func (param i32) (result i32)))
        \\  (func $inc (type $u) (i32.add (local.get 0) (i32.const 1)))
        \\  (func $dbl (type $u) (i32.mul (local.get 0) (i32.const 2)))
        \\  (elem declare func $dbl)
        \\  (func (export "run") (param $n i32) (param $x f64) (param $e i32)
        \\        (result i32 i64 f32 f64 i32 i64 i32)
        \\    (local $i i32) (local $a i64) (local $b f32) (local $c f64)
        \\    (local $nan32 f32) (local $nan64 f64) (local $f funcref) (local $g funcref)
        \\    (local $r externref) (local $neg i32) (local $acc i32)
        \\    (local.set $a (i64.const 0x8000000000000001))
        \\    (local.set $b (f32.const -1.5))
        \\    (local.set $c (local.get $x))
        \\    (local.set $nan32 (f32.reinterpret_i32 (i32.const 0xffa00001)))
        \\    (local.set $nan64 (f64.reinterpret_i64 (i64.const 0x7ff4000000000123)))
        \\    (local.set $f (ref.func $dbl))
        \\    (local.set $neg (i32.const -4))
        \\    (loop $l
        \\      (local.set $a (i64.mul (i64.add (local.get $a) (i64.extend_i32_u (local.get $i))) (i64.const 0x100000001b3)))
        \\      (local.set $b (f32.mul (local.get $b) (f32.const 1.0625)))
        \\      (local.set $c (f64.add (local.get $c) (f64.convert_i32_s (local.get $neg))))
        \\      (i32.store offset=16 (i32.and (local.get $neg) (i32.const 0xffc)) (local.get $i))
        \\      (local.set $acc (i32.add (local.get $acc) (i32.load offset=16 (i32.and (local.get $neg) (i32.const 0xffc)))))
        \\      (local.set $neg (i32.sub (local.get $neg) (i32.const 4)))
        \\      (table.set (i32.const 2) (local.get $f))
        \\      (local.set $acc (call_indirect (type $u) (local.get $acc) (i32.const 2)))
        \\      (local.set $acc (i32.add (local.get $acc) (ref.is_null (local.get $g))))
        \\      (local.set $acc (i32.add (local.get $acc) (ref.is_null (local.get $r))))
        \\      (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (local.get $n))))
        \\    (local.get $acc) (local.get $a) (local.get $b) (local.get $c)
        \\    (i32.reinterpret_f32 (local.get $nan32)) (i64.reinterpret_f64 (local.get $nan64))
        \\    (i32.add (local.get $neg) (local.get $e))))
    , "run", &.{ .{ .i32 = 40 }, .{ .f64 = 0.1 }, .{ .i32 = -7 } });
}

test "OSR transfers loops that test a counter's value from before its update" {
    if (comptime !supported) return error.SkipZigTest;
    // The latch needs the old value and the loop variable the new one, so the
    // two cannot share a location. `expectOsrMatches` fails on a refused
    // variant: these loops must transfer, not fall back.
    const latches = [_][]const u8{
        "(br_if $l (local.get $old))",
        "(br_if $l (i32.gt_s (local.get $old) (i32.const 0)))",
        "(br_if $x (i32.eqz (local.get $old))) (br $l)",
        "(br_table $x $l (local.get $old))",
        "(if (local.get $old) (then (br $l)) (else (br $x)))",
        "(br_if $l (i32.and (local.get $old) (i32.const 1))) (local.set $h (i32.add (local.get $h) (i32.const 5))) (br_if $l (local.get $old))",
    };
    for (latches) |latch| {
        for ([_][]const u8{ "", "(local.get $old)", "(i32.add (local.get $old) (local.get $n))" }) |after| {
            var wat: std.ArrayList(u8) = .empty;
            defer wat.deinit(gpa);
            try wat.appendSlice(gpa,
                \\(module (func (export "run") (param $n i32) (result i32 f64) (local $old i32) (local $h i32) (local $sum f64)
                \\  (block $x (loop $l
                \\    (local.set $old (local.get $n))
                \\    (local.set $h (i32.add (i32.mul (local.get $h) (i32.const 31)) (local.get $n)))
                \\    (local.set $sum (f64.add (f64.mul (local.get $sum) (f64.const 0.5)) (f64.convert_i32_s (local.get $old))))
                \\    (local.set $n (i32.sub (local.get $n) (i32.const 1)))
            );
            try wat.appendSlice(gpa, latch);
            try wat.appendSlice(gpa, "))\n (i32.xor (local.get $h)");
            try wat.appendSlice(gpa, if (after.len == 0) "(i32.const 0)" else after);
            try wat.appendSlice(gpa, ") (local.get $sum)))");
            try expectOsrMatches(wat.items, "run", &.{.{ .i32 = 30 }});
        }
    }
}

test "OSR keeps floats live across calls and loops with more of them than registers" {
    if (comptime !supported) return error.SkipZigTest;
    // Twenty accumulators arrive through general-purpose registers and the
    // stack and are then kept in XMM registers, none of which survives a call.
    var wat: std.ArrayList(u8) = .empty;
    defer wat.deinit(gpa);
    try wat.appendSlice(gpa,
        \\(module
        \\  (func $mix (param f64 f32) (result f64)
        \\    (f64.sub (f64.mul (local.get 0) (f64.const 0.75)) (f64.promote_f32 (f32.sqrt (f32.abs (local.get 1))))))
        \\  (func (export "run") (param $n i32) (result f64 f32) (local $i i32) (local $j i32)
        \\
    );
    const count = 10;
    for (0..count) |i| try wat.print(gpa, "(local $d{d} f64) (local $s{d} f32)", .{ i, i });
    for (0..count) |i| try wat.print(gpa, "(local.set $d{d} (f64.const {d}.125)) (local.set $s{d} (f32.const -{d}.5))\n", .{ i, i, i, i });
    try wat.appendSlice(gpa, "(loop $outer (local.set $j (i32.const 3))\n(loop $in\n");
    for (0..count) |i| try wat.print(gpa,
        \\(local.set $d{d} (f64.add (f64.mul (local.get $d{d}) (f64.const 0.5)) (local.get $d{d})))
        \\(local.set $s{d} (f32.sub (local.get $s{d}) (f32.demote_f64 (local.get $d{d}))))
        \\
    , .{ i, i, (i + 1) % count, i, (i + 3) % count, i });
    try wat.appendSlice(gpa, "(br_if $in (local.tee $j (i32.sub (local.get $j) (i32.const 1)))))\n");
    try wat.appendSlice(gpa, "(local.set $d4 (call $mix (local.get $d7) (local.get $s2)))\n");
    try wat.appendSlice(gpa, "(br_if $outer (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (local.get $n))))\n");
    try wat.appendSlice(gpa, "(f64.const 0)");
    for (0..count) |i| try wat.print(gpa, "(f64.mul (f64.const 1.5)) (f64.add (local.get $d{d}))\n", .{i});
    try wat.appendSlice(gpa, "(f32.const 0)");
    for (0..count) |i| try wat.print(gpa, "(f32.mul (f32.const 0.5)) (f32.add (local.get $s{d}))\n", .{i});
    try wat.appendSlice(gpa, "))");
    try expectOsrMatches(wat.items, "run", &.{.{ .i32 = 12 }});
}

test "OSR enters nested loops at any level and finishes the outer iterations" {
    if (comptime !supported) return error.SkipZigTest;
    // The headers visited first are at depth 1, 2 and 3; later thresholds land
    // mid-way through the innermost loop with partially advanced outer loops.
    try expectOsrMatches(
        \\(module (func (export "run") (param $n i32) (result i32)
        \\  (local $i i32) (local $j i32) (local $k i32) (local $h i32)
        \\  (loop $outer
        \\    (local.set $h (i32.xor (local.get $h) (i32.mul (local.get $i) (i32.const 0x9e3779b1))))
        \\    (local.set $j (i32.const 0))
        \\    (block $skip
        \\      (br_if $skip (i32.eq (i32.and (local.get $i) (i32.const 3)) (i32.const 3)))
        \\      (loop $mid
        \\        (local.set $h (i32.rotl (local.get $h) (i32.const 5)))
        \\        (local.set $k (local.get $j))
        \\        (loop $in
        \\          (local.set $h (i32.add (local.get $h) (i32.mul (local.get $k) (local.get $j))))
        \\          (br_if $in (i32.lt_u (local.tee $k (i32.add (local.get $k) (i32.const 1))) (i32.const 5))))
        \\        (local.set $h (i32.xor (local.get $h) (local.get $k)))
        \\        (local.set $j (i32.add (local.get $j) (i32.const 1)))
        \\        (br_if $outer (i32.and (i32.eq (local.get $j) (i32.const 3))
        \\                               (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (local.get $n))))
        \\        (br_if $mid (i32.lt_u (local.get $j) (i32.const 4))))
        \\      (local.set $h (i32.sub (local.get $h) (i32.const 77))))
        \\    (br_if $outer (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (local.get $n))))
        \\  (local.get $h)))
    , "run", &.{.{ .i32 = 9 }});
}

test "OSR carries loop parameters and operands below every enclosing frame" {
    if (comptime !supported) return error.SkipZigTest;
    // Values sit on the operand stack below the outer loop, between the loops,
    // and as parameters of both, with multi-value signatures that need synthetic
    // block types.
    try expectOsrMatches(
        \\(module (func (export "run") (param $n i32) (result i64 f64 i32)
        \\  (local $i i32) (local $j i32) (local $t i32)
        \\  (i64.const 0x1234567890abcdef)
        \\  (f64.const -0.75)
        \\  (i32.const 5) (i64.const 7)
        \\  (loop $outer (param i32 i64) (result i32 i64)
        \\    (i64.add (i64.const 3))
        \\    (local.set $j (i32.const 0))
        \\    (f32.const 2.5)
        \\    (i32.const 11) (f64.const 0.5)
        \\    (loop $in (param i32 f64) (result i32 f64)
        \\      (f64.mul (f64.const 1.5))
        \\      (local.set $j (i32.add (local.get $j) (i32.const 1)))
        \\      (br_if $in (i32.lt_u (local.get $j) (i32.const 4))))
        \\    (drop)
        \\    (local.set $t)
        \\    (i64.trunc_f32_s)
        \\    (i64.add)
        \\    (i64.add (i64.extend_i32_u (local.get $t)))
        \\    (br_if $outer (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (local.get $n))))
        \\  (i64.extend_i32_u (local.get $i))
        \\  (i64.mul)
        \\  (i32.wrap_i64)
        \\  (i32.add)))
    , "run", &.{.{ .i32 = 6 }});
}

test "OSR rebases br, br_if and br_table out of peeled loops" {
    if (comptime !supported) return error.SkipZigTest;
    for (0..7) |selector| {
        try expectOsrMatches(
            \\(module (func (export "run") (param $sel i32) (result i32)
            \\  (local $i i32) (local $j i32) (local $h i32)
            \\  (block $out (result i32)
            \\    (block $b2
            \\      (block $b1 (result i32)
            \\        (i32.const 1000)
            \\        (loop $outer (param i32) (result i32)
            \\          (local.set $h (i32.add (local.get $h)))
            \\          (local.set $j (i32.const 0))
            \\          (if (i32.and (local.get $i) (i32.const 1))
            \\            (then
            \\              (loop $a
            \\                (local.set $h (i32.mul (local.get $h) (i32.const 31)))
            \\                (br_if $a (i32.lt_u (local.tee $j (i32.add (local.get $j) (i32.const 1))) (i32.const 3)))))
            \\            (else
            \\              (loop $b
            \\                (local.set $h (i32.add (local.get $h) (i32.const 17)))
            \\                (br_if $b (i32.lt_u (local.tee $j (i32.add (local.get $j) (i32.const 1))) (i32.const 2))))))
            \\          (local.set $i (i32.add (local.get $i) (i32.const 1)))
            \\          (if (i32.gt_u (local.get $i) (i32.const 40)) (then (return (local.get $h))))
            \\          (block $arg (result i32)
            \\            (loop $c
            \\              (local.set $j (i32.add (local.get $j) (i32.const 1)))
            \\              (br_if $c (i32.lt_u (local.get $j) (i32.const 6)))
            \\              (if (i32.gt_u (local.get $i) (i32.const 5))
            \\                (then
            \\                  (local.get $i)
            \\                  (br_table $arg $outer $b1 $out $arg $outer
            \\                    (i32.add (local.get $sel) (i32.sub (local.get $i) (i32.const 6)))))))
            \\            (local.get $j))
            \\          (br_if $outer (i32.lt_u (local.get $i) (i32.const 12))))
            \\        (br_if $b2 (i32.and (local.get $h) (i32.const 1))))
            \\      (br $out (i32.xor (local.get $h))))
            \\    (i32.sub (i32.const 0) (local.get $h)))))
        , "run", &.{.{ .i32 = @intCast(selector) }});
    }
}

/// The baseline compiler takes every function of `wasm`.
fn expectNoFallback(wasm: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const module = try wamr.loader.load(wasm, arena.allocator());
    const result = try jit_tiering.compileModuleBaseline(arena.allocator(), &module, .{ .jit_tier = .tiered, .osr = true });
    try std.testing.expectEqual(0, result.ssa_fallback_count);
}

test "baseline code and OSR handle a switch with more than 256 nested blocks" {
    if (comptime !supported) return error.SkipZigTest;
    const cases = 300;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var wat: std.ArrayList(u8) = .empty;
    try wat.appendSlice(a,
        \\(module (func (export "run") (param $n i32) (result i32) (local $h i32)
        \\  loop $next
        \\    block $out
        \\
    );
    for (0..cases) |_| try wat.appendSlice(a, "block ");
    try wat.appendSlice(a, "local.get $h i32.const 300 i32.rem_u br_table");
    for (0..cases) |i| try wat.print(a, " {d}", .{i});
    try wat.appendSlice(a, " 0\n");
    for (0..cases) |i| try wat.print(a, "end local.get $h i32.const 31 i32.mul i32.const {d} i32.add local.set $h br {d}\n", .{ 7 * i + 1, cases - 1 - i });
    try wat.appendSlice(a,
        \\    end
        \\    local.get $n i32.const 1 i32.sub local.tee $n br_if $next
        \\  end
        \\  local.get $h))
    );
    try expectNoFallback(try assembleIn(a, wat.items));
    try expectOsrMatches(wat.items, "run", &.{.{ .i32 = 500 }});
}

test "baseline code and OSR pass more than 16 arguments of every type" {
    if (comptime !supported) return error.SkipZigTest;
    const count = 27;
    const kinds = [_][]const u8{ "i32", "i64", "f32", "f64" };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var params: std.ArrayList(u8) = .empty;
    var args: std.ArrayList(u8) = .empty;
    var sum: std.ArrayList(u8) = .empty;
    for (0..count) |i| {
        const kind = kinds[i % kinds.len];
        try params.print(a, " {s}", .{kind});
        // Distinct values, summed with distinct weights: no two can be swapped.
        const convert = ([_][]const u8{ "", "i64.extend_i32_s ", "f32.convert_i32_s ", "f64.convert_i32_s " })[i % kinds.len];
        if (convert.len != 0) try args.print(a, "({s}", .{convert});
        try args.print(a, "(i32.add (local.get $n) (i32.const {d}))", .{5 * i});
        if (convert.len != 0) try args.append(a, ')');
        const as_i64 = ([_][]const u8{ "i64.extend_i32_s", "", "i64.trunc_f32_s", "i64.trunc_f64_s" })[i % kinds.len];
        try sum.print(a, "(local.set $h (i64.add (i64.mul (local.get $h) (i64.const 1000003)) ", .{});
        if (as_i64.len == 0) try sum.print(a, "(local.get {d})))\n", .{i}) else try sum.print(a, "({s} (local.get {d}))))\n", .{ as_i64, i });
    }
    // Several results send the hidden pointer behind the arguments on the stack.
    const wat = try std.fmt.allocPrint(a,
        \\(module
        \\  (type $t (func (param{s}) (result i64 i32 f64)))
        \\  (table 1 funcref) (elem (i32.const 0) $f)
        \\  (func $f (type $t) (local $h i64) (local $k i32)
        \\    (loop $l
        \\      {s}
        \\      (br_if $l (i32.lt_u (local.tee $k (i32.add (local.get $k) (i32.const 1))) (i32.const 3))))
        \\    (local.get $h) (local.get $k) (f64.const -0.5))
        \\  (func (export "run") (param $n i32) (result i64 i32 f64)
        \\    (local $s i64) (local $i i32) (local $d f64)
        \\    (loop $l
        \\      (call $f {s}) (local.set $d) (local.set $i) (local.set $s (i64.xor (local.get $s)))
        \\      (call_indirect (type $t) {s} (i32.const 0)) (local.set $d) (local.set $i) (local.set $s (i64.add (local.get $s)))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\    (local.get $s) (local.get $i) (local.get $d)))
    , .{ params.items, sum.items, args.items, args.items });
    try expectNoFallback(try assembleIn(a, wat));
    try expectOsrMatches(wat, "run", &.{.{ .i32 = 30 }});
}

test "functions the baseline refuses keep their place at any number of compile threads" {
    if (comptime !supported) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var wat: std.ArrayList(u8) = .empty;
    try wat.appendSlice(a, "(module (func $f0 (param $x i32) (result i32) (local.get $x))\n");
    const last = 60;
    for (1..last + 1) |i| {
        const has_vectors = i % 3 == 0;
        try wat.print(a, "(func $f{d} (param $x i32) (result i32) {s}\n", .{ i, if (has_vectors) "(local $v v128)" else "" });
        // Relative calls to the function before this one and to a far one.
        try wat.print(a, "(local.set $x (i32.add (call $f{d} (local.get $x)) (call $f{d} (i32.const {d}))))\n", .{ i - 1, if (i > 3) i % 3 else 0, i });
        if (has_vectors) {
            for (0..60) |k| try wat.print(a, "(local.set $v (i32x4.add (i32x4.mul (local.get $v) (i32x4.splat (i32.const {d}))) (i32x4.splat (local.get $x))))\n", .{i * k + 3});
            try wat.appendSlice(a, "(local.set $x (i32x4.extract_lane 2 (local.get $v)))\n");
        }
        try wat.appendSlice(a, "(local.get $x))\n");
    }
    try wat.print(a, "(export \"run\" (func $f{d})))", .{last});
    const wasm = try assembleIn(a, wat.items);
    const module = try wamr.loader.load(wasm, a);

    var one = try jit_tiering.compileModuleBaseline(gpa, &module, .{ .jit_tier = .baseline });
    defer one.deinit(gpa);
    var many = try jit_tiering.compileModuleBaseline(gpa, &module, .{ .jit_tier = .baseline, .jobs = 8 });
    defer many.deinit(gpa);
    try std.testing.expectEqual(last / 3, one.ssa_fallback_count);
    try std.testing.expectEqualSlices(u32, one.offsets, many.offsets);
    try std.testing.expectEqualSlices(bool, one.fell_back_to_ssa, many.fell_back_to_ssa);
    try std.testing.expectEqualSlices(u8, one.code, many.code);

    const cwasm = try aot_compile.compileCoreWasm(gpa, wasm, .{ .jit_tier = .baseline, .jobs = 8 });
    defer gpa.free(cwasm);
    const aot_module = try aot_loader.load(cwasm, gpa);
    defer aot_loader.unload(&aot_module, gpa);
    const inst = try aot_runtime.instantiate(&aot_module, gpa);
    defer aot_runtime.destroy(inst);
    try aot_runtime.mapCodeExecutable(inst);
    const args = [_]types.Value{.{ .i32 = 77 }};
    try std.testing.expectEqual(try interpret(wasm, "run", &args), try execute(inst, wasm, "run", &args));
}

test "OSR forwards the hidden return pointer in a register and on the stack" {
    if (comptime !supported) return error.SkipZigTest;
    // One local plus the pointer fits the argument registers.
    try expectOsrMatches(
        \\(module (func (export "run") (param $n i32) (result i32 i64 f64)
        \\  (loop $l (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\  (i32.const -1) (i64.const -2) (f64.const 3.25)))
    , "run", &.{.{ .i32 = 30 }});
    // Eight parameters and four more locals push it far down the stack.
    try expectOsrMatches(
        \\(module (func (export "run") (param i32 i32 i32 i32 i32 i32 i32 i32) (result i32 i32 i64 f32)
        \\  (local $a i64) (local $b f32) (local $c i32) (local $d i64)
        \\  (loop $l
        \\    (local.set $a (i64.add (local.get $a) (i64.extend_i32_s (local.get 7))))
        \\    (local.set $b (f32.add (local.get $b) (f32.const 0.5)))
        \\    (local.set $c (i32.add (local.get $c) (local.get 6)))
        \\    (br_if $l (local.tee 0 (i32.sub (local.get 0) (i32.const 1)))))
        \\  (local.get $c) (i32.add (local.get 5) (local.get 3)) (local.get $a) (local.get $b)))
    , "run", &.{ .{ .i32 = 30 }, .{ .i32 = 2 }, .{ .i32 = 3 }, .{ .i32 = 4 }, .{ .i32 = 5 }, .{ .i32 = 6 }, .{ .i32 = 7 }, .{ .i32 = -8 } });
}

test "OSR code sees memory grown before and after the transfer" {
    if (comptime !supported) return error.SkipZigTest;
    try expectOsrMatches(
        \\(module (memory 1 64) (global $g (mut i32) (i32.const 3))
        \\ (func (export "run") (param $n i32) (result i32 i32)
        \\  (local $i i32) (local $h i32) (local $top i32)
        \\  (loop $l
        \\    (drop (memory.grow (i32.const 1)))
        \\    (local.set $top (i32.sub (i32.mul (memory.size) (i32.const 65536)) (i32.const 4)))
        \\    (i32.store (local.get $top) (i32.add (local.get $i) (global.get $g)))
        \\    (global.set $g (i32.add (global.get $g) (i32.load (local.get $top))))
        \\    (local.set $h (i32.add (i32.mul (local.get $h) (i32.const 33)) (i32.load (local.get $top))))
        \\    (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (local.get $n))))
        \\  (local.get $h) (i32.add (memory.size) (global.get $g))))
    , "run", &.{.{ .i32 = 30 }});
}

test "OSR code traps like baseline code after the transfer" {
    if (comptime !supported) return error.SkipZigTest;
    const wat =
        \\(module (memory 1) (global $seen (mut i32) (i32.const 0))
        \\ (func (export "run") (param $n i32) (param $kind i32) (result i32)
        \\  (local $i i32)
        \\  (loop $l
        \\    (global.set $seen (local.get $i))
        \\    (if (i32.eq (local.get $i) (i32.const 28))
        \\      (then
        \\        (block $div (block $oob (block $unreachable
        \\          (br_table $unreachable $oob $div (local.get $kind)))
        \\          (unreachable))
        \\          (drop (i32.load (i32.const 0x7ffffff0))))
        \\        (drop (i32.div_u (i32.const 1) (i32.const 0)))))
        \\    (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (local.get $n))))
        \\  (local.get $i))
        \\ (func (export "seen") (result i32) (global.get $seen)))
    ;
    const wasm = try assemble(wat);
    defer gpa.free(wasm);
    for (0..3) |kind| {
        for ([_]i32{ 1, 9 }) |threshold| {
            var run = try Run.init(wasm, threshold, .force, .{});
            defer run.deinit();
            const args = [_]types.Value{ .{ .i32 = 100 }, .{ .i32 = @intCast(kind) } };
            try std.testing.expectEqual(@as(Outcome, null), try execute(run.inst, wasm, "run", &args));
            try std.testing.expectEqual(@as(u32, 1), run.transfers());
            // The trap is attributed to the function, not to unknown code.
            const code = run.inst.tiering.osr.functions.get(0).?.list.items[0].code.?;
            const hit = run.inst.tiering.locateCode(@intFromPtr(code.addr) + 5).?;
            try std.testing.expectEqual(@as(u32, 0), hit.local_idx);
            try std.testing.expectEqual(@as(usize, 5), hit.offset);
            // The instance stays usable, and later activations transfer again.
            try std.testing.expectEqual(@as(u64, 28), (try execute(run.inst, wasm, "seen", &.{})).?[0]);
            const ok = try execute(run.inst, wasm, "run", &.{ .{ .i32 = 20 }, .{ .i32 = 0 } });
            try std.testing.expectEqual(@as(u64, 20), ok.?[0]);
            try std.testing.expectEqual(@as(u32, 2), run.transfers());
        }
    }
}

test "OSR transfers each activation of a recursive function independently" {
    if (comptime !supported) return error.SkipZigTest;
    try expectOsrMatches(
        \\(module (func $f (export "run") (param $n i32) (param $x i64) (result i64)
        \\  (local $i i32) (local $acc i64)
        \\  (loop $l
        \\    (local.set $acc (i64.add (i64.mul (local.get $acc) (i64.const 31)) (local.get $x)))
        \\    (if (i32.and (i32.gt_s (local.get $n) (i32.const 0)) (i32.eq (local.get $i) (i32.const 3)))
        \\      (then (local.set $acc (i64.xor (local.get $acc)
        \\        (call $f (i32.sub (local.get $n) (i32.const 1)) (i64.add (local.get $x) (i64.const 7)))))))
        \\    (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (i32.const 6))))
        \\  (local.get $acc)))
    , "run", &.{ .{ .i32 = 25 }, .{ .i64 = 5 } });
}

test "OSR matches the interpreter on random structured programs" {
    if (comptime !supported) return error.SkipZigTest;
    var transfers: u32 = 0;
    for (0..24) |seed| {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const program = try program_gen.generate(arena.allocator(), seed, 16);
        var prng = std.Random.DefaultPrng.init(seed);
        const args = try arena.allocator().alloc(types.Value, program.params.len);
        for (args, program.params) |*arg, kind| arg.* = switch (kind) {
            .i64 => .{ .i64 = prng.random().int(i64) >> 20 },
            else => .{ .i32 = prng.random().int(i32) >> 8 },
        };
        const expected = canonicalNans(program.results, try interpret(program.bytes, "run", args));
        for ([_]i32{ 1, 3, 8, 21 }) |threshold| {
            var run = try Run.init(program.bytes, threshold, .force, .{});
            defer run.deinit();
            errdefer std.debug.print("seed {d}, threshold {d}\n", .{ seed, threshold });
            const actual = canonicalNans(program.results, try execute(run.inst, program.bytes, "run", args));
            try std.testing.expectEqual(expected, actual);
            transfers += run.transfers();
        }
    }
    try std.testing.expect(transfers > 24);
}

/// NaN payloads of computed results are nondeterministic in Wasm.
fn canonicalNans(kinds: []const program_gen.Kind, outcome: Outcome) Outcome {
    var bits = outcome orelse return null;
    for (kinds, bits[0..kinds.len]) |kind, *b| switch (kind) {
        .f32 => if (std.math.isNan(@as(f32, @bitCast(@as(u32, @truncate(b.*)))))) {
            b.* = 0x7fc00000;
        },
        .f64 => if (std.math.isNan(@as(f64, @bitCast(b.*)))) {
            b.* = 0x7ff8000000000000;
        },
        else => {},
    };
    return bits;
}

// ── Policy, lifetime and concurrency ────────────────────────────────────────

/// `run(n)` hashes `n` iterations; `twice(n)` calls it two times.
const hash_wat =
    \\(module
    \\  (func $run (export "run") (param $n i32) (result i64)
    \\    (local $h i64) (local $i i32)
    \\    (loop $l
    \\      (local.set $h (i64.add (i64.mul (local.get $h) (i64.const 0x100000001b3)) (i64.extend_i32_u (local.get $i))))
    \\      (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (local.get $n))))
    \\    (local.get $h))
    \\  (func (export "twice") (param $n i32) (result i64)
    \\    (i64.xor (call $run (local.get $n)) (i64.rotl (call $run (local.get $n)) (i64.const 1)))))
;

fn hash(n: i32) u64 {
    var h: u64 = 0;
    for (0..@intCast(n)) |i| h = h *% 0x100000001b3 +% i;
    return h;
}

/// Asserts that a scope returned every code mapping it made.
const CodeCacheCheck = struct {
    bytes: usize,
    mappings: usize,

    fn init() CodeCacheCheck {
        return .{ .bytes = aot_runtime.JitCodeCache.residentBytes(), .mappings = aot_runtime.JitCodeCache.mappingCount() };
    }

    fn verify(self: CodeCacheCheck) !void {
        try std.testing.expectEqual(self.bytes, aot_runtime.JitCodeCache.residentBytes());
        try std.testing.expectEqual(self.mappings, aot_runtime.JitCodeCache.mappingCount());
    }
};

test "OSR compiles a variant for one long activation and Tier-1 only on the next call" {
    if (comptime !supported) return error.SkipZigTest;
    const wasm = try assemble(hash_wat);
    defer gpa.free(wasm);
    var run = try Run.init(wasm, 64, .on, .{});
    defer run.deinit();
    const ts = &run.inst.tiering;

    // Hot enough to note, too short to be worth a variant.
    try std.testing.expectEqual(hash(500), (try execute(run.inst, wasm, "run", &.{.{ .i32 = 500 }})).?[0]);
    try std.testing.expect(ts.worker_thread == null);

    // The next entry requests Tier-1 for the function the loop marked hot.
    try std.testing.expectEqual(hash(3), (try execute(run.inst, wasm, "run", &.{.{ .i32 = 3 }})).?[0]);
    ts.waitForIdle();
    try std.testing.expectEqual(aot_runtime.TierState.tier1_ready, ts.slotState(0));
    try std.testing.expectEqual(@as(u32, 0), ts.osr.compiled.load(.acquire));

    // A single call that keeps looping switches over while it runs. On a busy machine a
    // loop can end before the variant is compiled, so try longer ones too.
    for ([_]i32{ 20_000_000, 100_000_000, 500_000_000, 2_000_000_000 }) |n| {
        var long = try Run.init(wasm, 64, .on, .{});
        defer long.deinit();
        try std.testing.expectEqual(hash(n), (try execute(long.inst, wasm, "run", &.{.{ .i32 = n }})).?[0]);
        if (long.transfers() == 0) continue;
        try std.testing.expectEqual(@as(u32, 1), long.inst.tiering.osr.compiled.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), long.transfers());
        try std.testing.expectEqual(aot_runtime.TierState.tier0_ready, long.inst.tiering.slotState(0));
        break;
    } else return error.TestUnexpectedResult;
}

test "OSR works from lazily compiled baseline code" {
    if (comptime !supported) return error.SkipZigTest;
    const check = CodeCacheCheck.init();
    const wasm = try assemble(hash_wat);
    defer gpa.free(wasm);
    {
        const cwasm = try aot_compile.compileCoreWasm(gpa, wasm, .{ .jit_tier = .tiered, .osr = .force, .baseline_lazy_skip = &.{ true, false } });
        defer gpa.free(cwasm);
        var module = try aot_loader.load(cwasm, gpa);
        defer aot_loader.unload(&module, gpa);
        const inst = try aot_runtime.instantiate(&module, gpa);
        defer aot_runtime.destroy(inst);
        try aot_runtime.mapCodeExecutable(inst);
        try jit_tiering.attachTiering(inst, wasm, .{ .tier1_threshold = 7, .osr = .force, .lazy_local_indices = &.{0} }, gpa);
        const h = hash(100);
        try std.testing.expectEqual(h ^ std.math.rotl(u64, h, 1), (try execute(inst, wasm, "twice", &.{.{ .i32 = 100 }})).?[0]);
        try std.testing.expectEqual(@as(u32, 2), inst.tiering.osr.transfers.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), inst.tiering.osr.compiled.load(.acquire));
    }
    try check.verify();
}

test "OSR failure and budget exhaustion leave baseline code running" {
    if (comptime !supported) return error.SkipZigTest;
    const check = CodeCacheCheck.init();
    const wasm = try assemble(hash_wat);
    defer gpa.free(wasm);
    {
        var run = try Run.init(wasm, 3, .force, .{});
        defer run.deinit();
        aot_runtime.JitCodeCache.budget_bytes = aot_runtime.JitCodeCache.residentBytes() + 1;
        defer aot_runtime.JitCodeCache.budget_bytes = 0;
        for (0..3) |_| try std.testing.expectEqual(hash(9000), (try execute(run.inst, wasm, "run", &.{.{ .i32 = 9000 }})).?[0]);
        try std.testing.expectEqual(@as(u32, 0), run.transfers());
        // A failed variant is not retried by later activations.
        try std.testing.expectEqual(@as(u32, 1), run.inst.tiering.osr.failed.load(.acquire));
    }
    try check.verify();
}

test "OSR declines loop nests whose peeled continuation would be too large" {
    if (comptime !supported) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    // 60 nested single-iteration loops, each with some ballast to repeat.
    var wat: std.ArrayList(u8) = .empty;
    try wat.appendSlice(a, "(module (func (export \"run\") (param $n i32) (result i32) (local $h i32)\n");
    for (0..60) |_| {
        try wat.appendSlice(a, "(loop\n");
        for (0..24) |_| try wat.appendSlice(a, "(local.set $h (i32.add (i32.mul (local.get $h) (i32.const 31)) (local.get $n)))\n");
    }
    for (0..60) |_| try wat.appendSlice(a, "(br_if 0 (i32.const 0)))\n");
    try wat.appendSlice(a, "(local.get $h)))");
    const wasm = try assemble(wat.items);
    defer gpa.free(wasm);
    const args = [_]types.Value{.{ .i32 = 5 }};
    const expected = try interpret(wasm, "run", &args);
    var run = try Run.init(wasm, 60, .force, .{});
    defer run.deinit();
    try std.testing.expectEqual(expected, try execute(run.inst, wasm, "run", &args));
    try std.testing.expectEqual(@as(u32, 0), run.transfers());
    try std.testing.expectEqual(@as(u32, 1), run.inst.tiering.osr.failed.load(.acquire));
}

test "OSR never enters another instance's variant through a foreign VmCtx" {
    if (comptime !supported) return error.SkipZigTest;
    const wasm = try assemble(hash_wat);
    defer gpa.free(wasm);
    var run = try Run.init(wasm, 1, .force, .{});
    defer run.deinit();
    _ = try execute(run.inst, wasm, "run", &.{.{ .i32 = 10 }});
    try std.testing.expectEqual(@as(u32, 1), run.transfers());

    // Same function and loop, but polled by code this instance does not own.
    const loop_offset = run.inst.tiering.osr.functions.get(0).?.list.items[0].loop_offset;
    var activation: aot_runtime.OsrActivation = .{ .countdown = 0, .polls = 0 };
    try std.testing.expectEqual(@as(usize, 0), aot_runtime.osrPollHelper(&run.inst.vmctx, loop_offset, 0, &activation));
    try std.testing.expectEqual(std.math.maxInt(i32), activation.countdown);
    try std.testing.expectEqual(@as(u32, 1), run.transfers());
}

test "OSR code keeps polling for cancellation" {
    if (comptime !supported) return error.SkipZigTest;
    // Far longer than the test runs unless the loop observes the flag.
    const wasm = try assemble(
        \\(module (func (export "run") (result i64) (local $i i64)
        \\  (loop $l (br_if $l (i64.lt_u (local.tee $i (i64.add (local.get $i) (i64.const 1))) (i64.const 0x7fffffffffffffff))))
        \\  (local.get $i)))
    );
    defer gpa.free(wasm);
    var run = try Run.init(wasm, 1, .force, .{ .cancel_points = true });
    defer run.deinit();
    const Canceller = struct {
        fn main(inst: *aot_runtime.AotInstance) void {
            while (inst.tiering.osr.transfers.load(.acquire) == 0) std.Thread.yield() catch {};
            inst.requestCancel();
        }
    };
    const thread = try std.Thread.spawn(.{}, Canceller.main, .{run.inst});
    defer thread.join();
    try std.testing.expectEqual(@as(Outcome, null), try execute(run.inst, wasm, "run", &.{}));
}

test "OSR variants are shared by threads racing through the same loop" {
    if (comptime !supported or builtin.single_threaded) return error.SkipZigTest;
    const check = CodeCacheCheck.init();
    const wasm = try assemble(hash_wat);
    defer gpa.free(wasm);
    const Caller = struct {
        inst: *aot_runtime.AotInstance,
        wasm: []const u8,
        n: i32,
        failures: u32 = 0,

        fn main(self: *@This()) void {
            // Without a context of its own a thread borrows the instance's.
            var context: wamr.execution_context.ThreadExecutionContext = .{};
            const scope = context.enter();
            defer scope.deinit();
            for (0..8) |round| {
                const n = self.n + @as(i32, @intCast(round));
                const got = execute(self.inst, self.wasm, "run", &.{.{ .i32 = n }}) catch null;
                if (got == null or got.?[0] != hash(n)) self.failures += 1;
            }
        }
    };
    for ([_]jit_tiering.OsrMode{ .force, .on }) |mode| {
        var run = try Run.init(wasm, 5, mode, .{});
        defer run.deinit();
        var callers: [8]Caller = undefined;
        var threads: [callers.len]std.Thread = undefined;
        for (&callers, &threads, 0..) |*caller, *thread, i| {
            caller.* = .{ .inst = run.inst, .wasm = wasm, .n = 30_000 + 7 * @as(i32, @intCast(i)) };
            thread.* = try std.Thread.spawn(.{}, Caller.main, .{caller});
        }
        for (threads) |thread| thread.join();
        for (callers) |caller| try std.testing.expectEqual(@as(u32, 0), caller.failures);
        if (mode == .force) {
            // One compile, however many activations asked for it.
            try std.testing.expectEqual(@as(u32, 1), run.inst.tiering.osr.compiled.load(.acquire));
            try std.testing.expectEqual(@as(u32, callers.len * 8), run.transfers());
        }
    }
    try check.verify();
}

test "destroying an instance with an OSR compile pending reclaims everything" {
    if (comptime !supported) return error.SkipZigTest;
    const check = CodeCacheCheck.init();
    const wasm = try assemble(hash_wat);
    defer gpa.free(wasm);
    for (0..40) |i| {
        var run = try Run.init(wasm, 1, .on, .{});
        defer run.deinit();
        // Long enough to request the variant, at varying distances from its
        // completion: queued, compiling, publishing or already entered.
        const n: i32 = 1200 + @as(i32, @intCast(i * i * 100));
        try std.testing.expectEqual(hash(n), (try execute(run.inst, wasm, "run", &.{.{ .i32 = n }})).?[0]);
    }
    try check.verify();
}

test "OSR leaves a deep recursion enough native stack" {
    if (comptime !supported or builtin.single_threaded) return error.SkipZigTest;
    const recurse =
        \\  (loop $l
        \\    (local.set $sum (i32.add (local.get $sum) (local.get $i)))
        \\    (br_if $l (local.tee $i (i32.sub (local.get $i) (i32.const 1)))))
        \\  (if (local.get $n) (then (local.set $sum (i32.add (local.get $sum)
        \\    (call $f (i32.sub (local.get $n) (i32.const 1)))))))
        \\  (local.get $sum)))
    ;
    const signature = "(module (func $f (export \"run\") (param $n i32) (result i32) (local $sum i32) (local $i i32) ";
    const Case = struct {
        wat: []const u8,
        iterations: i32,
        depth: i32,
        transfers: bool = true,
        result: anyerror!void = {},

        fn main(self: *@This()) void {
            self.result = self.check();
        }

        fn check(self: *const @This()) !void {
            const wasm = try assemble(self.wat);
            defer gpa.free(wasm);
            var run = try Run.init(wasm, 1, .force, .{});
            defer run.deinit();
            const got = try execute(run.inst, wasm, "run", &.{.{ .i32 = self.depth }});
            const per_level = @divExact(self.iterations * (self.iterations + 1), 2);
            try std.testing.expectEqual(@as(u64, @intCast((self.depth + 1) * per_level)), got.?[0]);
            // The outer activations transferred, the inner ones declined.
            try std.testing.expectEqual(self.transfers, run.transfers() > 0);
            try std.testing.expect(run.transfers() < self.depth);
        }
    };
    const unused: [400][4]u8 = comptime @splat("i64 ".*);
    // Windows cannot take more than one guard page of stack at once.
    const large_declined = builtin.os.tag == .windows;
    // Its threads have at least the stack of the executable, not just the
    // 1 MiB asked for below, and more activations fit before one declines.
    const many = if (builtin.os.tag == .windows) 20_000 else 3000;
    var cases = [_]Case{
        .{ .wat = signature ++ "(local " ++ comptime std.mem.sliceAsBytes(&unused) ++ ") (local.set $i (i32.const 1))" ++ recurse, .iterations = 1, .depth = 150, .transfers = !large_declined },
        .{ .wat = signature ++ "(local.set $i (i32.const 30))" ++ recurse, .iterations = 30, .depth = many },
    };
    for (&cases) |*case| {
        const thread = try std.Thread.spawn(.{ .stack_size = 1024 * 1024 }, Case.main, .{case});
        thread.join();
        try case.result;
    }
}

test "forced OSR waits for the compile of another loop in the same function" {
    if (comptime !supported or builtin.single_threaded) return error.SkipZigTest;
    const wasm = try assemble(
        \\(module (func (export "run") (param $which i32) (result i32) (local $i i32) (local $s i32)
        \\  (local.set $i (i32.const 50))
        \\  (if (local.get $which)
        \\    (then (loop $a
        \\      (local.set $s (i32.add (local.get $s) (local.get $i)))
        \\      (br_if $a (local.tee $i (i32.sub (local.get $i) (i32.const 1))))))
        \\    (else (loop $b
        \\      (local.set $s (i32.sub (local.get $s) (local.get $i)))
        \\      (br_if $b (local.tee $i (i32.sub (local.get $i) (i32.const 1)))))))
        \\  (local.get $s)))
    );
    defer gpa.free(wasm);
    const Caller = struct {
        inst: *aot_runtime.AotInstance,
        wasm: []const u8,
        which: i32,
        ok: bool = false,

        fn main(self: *@This()) void {
            var context: wamr.execution_context.ThreadExecutionContext = .{};
            const scope = context.enter();
            defer scope.deinit();
            const got = execute(self.inst, self.wasm, "run", &.{.{ .i32 = self.which }}) catch return;
            const want: i32 = if (self.which != 0) 1275 else -1275;
            self.ok = got != null and got.?[0] == @as(u32, @bitCast(want));
        }
    };
    for (0..10) |_| {
        var run = try Run.init(wasm, 5, .force, .{});
        defer run.deinit();
        var callers: [6]Caller = undefined;
        var threads: [callers.len]std.Thread = undefined;
        for (&callers, &threads, 0..) |*caller, *thread, i| {
            caller.* = .{ .inst = run.inst, .wasm = wasm, .which = @intCast(i % 2) };
            thread.* = try std.Thread.spawn(.{}, Caller.main, .{caller});
        }
        for (threads) |thread| thread.join();
        for (callers) |caller| try std.testing.expect(caller.ok);
        try std.testing.expectEqual(@as(u32, callers.len), run.transfers());
    }
}

test "OSR reserves nothing in a function without loops" {
    if (comptime !supported) return error.SkipZigTest;
    // The immediate has the encoding of the `loop` opcode.
    const wasm = try assemble("(module (func (export \"run\") (result i32) (block (nop)) (i32.const 3)))");
    defer gpa.free(wasm);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const module = try wamr.loader.load(wasm, arena.allocator());
    var code: [2][]const u8 = undefined;
    for (&code, [_]bool{ false, true }) |*bytes, osr| {
        bytes.* = (try wamr.baseline_x86_64.compileFunction(&module, 0, &.{}, arena.allocator(), .{ .osr = osr })).code;
    }
    try std.testing.expectEqualSlices(u8, code[0], code[1]);
}

test "WAMR_JIT_OSR selects the OSR mode" {
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    const default = jit_tiering.osrModeFromEnv(&env);
    for ([_]struct { []const u8, jit_tiering.OsrMode }{
        .{ "1", .on },      .{ "true", .on },     .{ "on", .on },       .{ "ON", .on },
        .{ "0", .off },     .{ "false", .off },   .{ "off", .off },     .{ "Off", .off },
        .{ "False", .off }, .{ "", .off },        .{ "Force", .force }, .{ "force", .force },
        .{ "2", default },  .{ "offf", default },
    }) |case| {
        try env.put("WAMR_JIT_OSR", case[0]);
        try std.testing.expectEqual(case[1], jit_tiering.osrModeFromEnv(&env));
    }
}
