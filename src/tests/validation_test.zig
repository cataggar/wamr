//! Validation rules about references and declared types. Each pair is a module
//! that is valid and one that differs in the type the rule is about.
//!
//! Part of the `trap_order_test.zig` binary.

const std = @import("std");
const wamr = @import("wamr");

const expectModesPass = @import("trap_order_test.zig").expectModesPass;

const Pair = struct { valid: []const u8, invalid: []const u8 };

fn expectRules(definitions: []const u8, pairs: []const Pair) !void {
    for (pairs) |pair| {
        errdefer std.debug.print("{s}\n", .{pair.valid});
        // The assembler leaks what it knows about some modules.
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const script = try std.mem.concat(arena.allocator(), u8, &.{
            "(module ", definitions, pair.valid, ")\n(assert_invalid (module ", definitions, pair.invalid, ") \"\")\n",
        });
        try expectModesPass(&.{.interp}, arena.allocator(), "validation", script);
    }
}

const functions =
    \\(type $t (func)) (type $u (func (param i64))) (type $both (func (result (ref $t) i32)))
    \\(func $f (type $t)) (func $g (type $u)) (elem declare func $f $g)
;

test "a function reference keeps its type on the way through blocks and branches" {
    try expectRules(functions, &.{
        .{
            .valid = "(func (ref.func $f) (block (param (ref $t)) (drop)))",
            .invalid = "(func (ref.func $f) (block (param (ref $u)) (drop)))",
        },
        .{
            .valid = "(func (ref.func $f) (loop (param (ref $t)) (br 0)))",
            .invalid = "(func (ref.func $f) (loop (param (ref $t)) (br 0 (ref.func $g))))",
        },
        .{
            .valid = "(func (result (ref func)) (if (result (ref func)) (i32.const 1) (then (ref.func $f)) (else (ref.func $g))))",
            .invalid = "(func (result (ref $t)) (if (result (ref $t)) (i32.const 1) (then (ref.func $f)) (else (ref.func $g))))",
        },
        .{
            .valid = "(func (result (ref $t)) (br 0 (ref.func $f)))",
            .invalid = "(func (result (ref $t)) (br 0 (ref.func $g)))",
        },
        .{
            .valid = "(func (result (ref $t)) (br_if 0 (ref.func $f) (i32.const 0)))",
            .invalid = "(func (result (ref $t)) (br_if 0 (ref.func $g) (i32.const 0)) (drop) (ref.func $f))",
        },
        .{
            .valid = "(func (block (result (ref $t)) (br_table 0 0 (ref.func $f) (i32.const 0))) (drop))",
            .invalid = "(func (block (result (ref $u)) (br_table 0 0 (ref.func $f) (i32.const 0))) (drop))",
        },
        .{
            // The first label takes any function, the default one does not.
            .valid = "(func (block (result (ref func)) (block (result (ref func)) (br_table 0 1 (ref.func $g) (i32.const 0)))) (drop))",
            .invalid = "(func (block (result (ref $t)) (block (result (ref func)) (br_table 0 1 (ref.func $g) (i32.const 0))) (drop) (ref.func $f)) (drop))",
        },
        .{
            .valid = "(func (result (ref $t)) (return (ref.func $f)))",
            .invalid = "(func (result (ref $t)) (return (ref.func $g)))",
        },
        .{
            .valid = "(func (param (ref null $t)) (result (ref $t)) (br_on_non_null 0 (local.get 0)) (ref.func $f))",
            .invalid = "(func (param (ref null $u)) (result (ref $t)) (br_on_non_null 0 (local.get 0)) (ref.func $f))",
        },
        .{
            .valid = "(func (param (ref null $t)) (result (ref $t)) (block (br_on_null 0 (local.get 0)) (return)) (ref.func $f))",
            .invalid = "(func (param (ref null $u)) (result (ref $t)) (block (br_on_null 0 (local.get 0)) (return)) (ref.func $f))",
        },
    });
}

test "a function reference keeps its type in variables, tables and segments" {
    try expectRules(functions, &.{
        .{
            .valid = "(global $x (mut (ref null $t)) (ref.null $t)) (func (global.set $x (ref.func $f)))",
            .invalid = "(global $x (mut (ref null $u)) (ref.null $u)) (func (global.set $x (ref.func $f)))",
        },
        .{ .valid = "(global (ref $t) (ref.func $f))", .invalid = "(global (ref $u) (ref.func $f))" },
        .{
            .valid = "(global $x (ref $t) (ref.func $f)) (global (ref null $t) (global.get $x))",
            .invalid = "(global $x (ref $t) (ref.func $f)) (global (ref null $u) (global.get $x))",
        },
        .{
            .valid = "(func (local (ref null $t)) (local.set 0 (ref.func $f)))",
            .invalid = "(func (local (ref null $u)) (local.set 0 (ref.func $f)))",
        },
        .{
            .valid = "(func (local (ref $t)) (local.set 0 (ref.func $f)) (drop (local.get 0)))",
            .invalid = "(func (local (ref $t)) (block (local.set 0 (ref.func $f))) (drop (local.get 0)))",
        },
        .{
            .valid = "(table $x 1 (ref null $t)) (func (table.set $x (i32.const 0) (ref.func $f)))",
            .invalid = "(table $x 1 (ref null $u)) (func (table.set $x (i32.const 0) (ref.func $f)))",
        },
        .{
            .valid = "(table $x 1 (ref null $t)) (func (drop (table.grow $x (ref.func $f) (i32.const 1))))",
            .invalid = "(table $x 1 (ref null $u)) (func (drop (table.grow $x (ref.func $f) (i32.const 1))))",
        },
        .{
            .valid = "(table $x 1 (ref null $t)) (func (table.fill $x (i32.const 0) (ref.func $f) (i32.const 1)))",
            .invalid = "(table $x 1 (ref null $u)) (func (table.fill $x (i32.const 0) (ref.func $f) (i32.const 1)))",
        },
        .{
            .valid = "(table $x 1 funcref) (table $y 1 (ref null $t)) (func (table.copy $x $y (i32.const 0) (i32.const 0) (i32.const 1)))",
            .invalid = "(table $x 1 (ref null $t)) (table $y 1 funcref) (func (table.copy $x $y (i32.const 0) (i32.const 0) (i32.const 1)))",
        },
        .{
            .valid = "(table $x 1 funcref) (elem $e (ref $t) (ref.func $f)) (func (table.init $x $e (i32.const 0) (i32.const 0) (i32.const 1)))",
            .invalid = "(table $x 1 (ref null $u)) (elem $e (ref $t) (ref.func $f)) (func (table.init $x $e (i32.const 0) (i32.const 0) (i32.const 1)))",
        },
        .{
            .valid = "(table $x 1 (ref null $t)) (elem (table $x) (i32.const 0) (ref $t) (ref.func $f))",
            .invalid = "(table $x 1 (ref null $t)) (elem (table $x) (i32.const 0) (ref $u) (ref.func $g))",
        },
        .{
            .valid = "(table $x 1 funcref) (elem (table $x) (i32.const 0) func $f)",
            .invalid = "(table $x 1 (ref null $t)) (elem (table $x) (i32.const 0) func $f)",
        },
        .{ .valid = "(elem (ref $t) (ref.func $f))", .invalid = "(elem (ref $t) (ref.func $g))" },
        .{ .valid = "(table 1 (ref $t) (ref.func $f))", .invalid = "(table 1 (ref $t) (ref.func $g))" },
        .{ .valid = "(table 1 (ref null $t))", .invalid = "(table 1 (ref $t))" },
    });
}

test "calls and selections take references of the right type" {
    try expectRules(functions, &.{
        .{
            .valid = "(func (call_ref $t (ref.func $f)))",
            .invalid = "(func (call_ref $t (ref.func $g)))",
        },
        .{
            .valid = "(func (return_call_ref $u (i64.const 1) (ref.func $g)))",
            .invalid = "(func (return_call_ref $u (i64.const 1) (ref.func $f)))",
        },
        .{
            .valid = "(func (param (ref null $t))) (func (call 2 (ref.func $f)))",
            .invalid = "(func (param (ref null $u))) (func (call 2 (ref.func $f)))",
        },
        .{
            .valid = "(table $x 1 funcref) (func (call_indirect $x (type $t) (i32.const 0)))",
            .invalid = "(table $x 1 externref) (func (call_indirect $x (type $t) (i32.const 0)))",
        },
        .{
            .valid = "(func (result (ref null func)) (select (result (ref null func)) (ref.func $f) (ref.func $g) (i32.const 0)))",
            .invalid = "(func (result (ref null $t)) (select (result (ref null $t)) (ref.func $f) (ref.func $g) (i32.const 0)))",
        },
        .{
            .valid = "(func (drop (select (i64.const 1) (i64.const 2) (i32.const 0))))",
            .invalid = "(func (drop (select (ref.func $f) (ref.func $f) (i32.const 0))))",
        },
        .{
            .valid = "(func (drop (ref.is_null (ref.func $f))))",
            .invalid = "(func (drop (ref.is_null (i64.const 1))))",
        },
        .{
            .valid = "(func (drop (ref.as_non_null (ref.func $f))))",
            .invalid = "(func (drop (ref.as_non_null (i64.const 1))))",
        },
        .{
            .valid = "(func (result (ref $t) i32) (ref.func $f) (i32.const 1))",
            .invalid = "(func (result (ref $t) i32) (ref.func $g) (i32.const 1))",
        },
        .{
            .valid = "(func (type $both) (return_call 3)) (func (type $both) (unreachable))",
            .invalid = "(func (type $t) (return_call 3)) (func (type $both) (unreachable))",
        },
    });
}

test "exceptions bring the values that their label takes" {
    try expectRules(functions ++ "(tag $e (param i64)) (tag $r (param (ref $t)))", &.{
        .{
            .valid = "(func (throw $e (i64.const 1)))",
            .invalid = "(func (throw $e (f32.const 1)))",
        },
        .{
            .valid = "(func (throw $r (ref.func $f)))",
            .invalid = "(func (throw $r (ref.func $g)))",
        },
        .{
            .valid = "(func (block (result i64) (try_table (catch $e 0)) (i64.const 1)) (drop))",
            .invalid = "(func (block (result f32) (try_table (catch $e 0)) (f32.const 1)) (drop))",
        },
        .{
            .valid = "(func (block (result (ref $t)) (try_table (catch $r 0)) (ref.func $f)) (drop))",
            .invalid = "(func (block (result (ref $u)) (try_table (catch $r 0)) (ref.func $g)) (drop))",
        },
        .{
            .valid = "(func (block (result i64 exnref) (try_table (catch_ref $e 0)) (unreachable)) (drop) (drop))",
            .invalid = "(func (block (result i64) (try_table (catch_ref $e 0)) (unreachable)) (drop))",
        },
        .{
            .valid = "(func (block (try_table (catch_all 0))))",
            .invalid = "(func (block (try_table (catch_all 2))))",
        },
    });
}

test "a declared type fits its supertype" {
    try expectRules("(type $a (sub (func (param i64)))) (type $s (sub (struct (field i32) (field (mut i64)))))", &.{
        .{
            .valid = "(type (sub $a (func (param i64))))",
            .invalid = "(type (sub $a (func (param f64))))",
        },
        .{
            .valid = "(type $p (sub (func (param (ref $a))))) (type (sub $p (func (param (ref func)))))",
            .invalid = "(type $p (sub (func (param (ref func))))) (type (sub $p (func (param (ref $a)))))",
        },
        .{
            .valid = "(type $p (sub (func (result (ref func))))) (type (sub $p (func (result (ref $a)))))",
            .invalid = "(type $p (sub (func (result (ref $a))))) (type (sub $p (func (result (ref func)))))",
        },
        .{
            .valid = "(type (sub $s (struct (field i32) (field (mut i64)) (field f32))))",
            .invalid = "(type (sub $s (struct (field i32))))",
        },
        .{
            .valid = "(type (sub $s (struct (field i32) (field (mut i64)))))",
            .invalid = "(type (sub $s (struct (field i32) (field i64))))",
        },
        .{
            .valid = "(type $p (sub (array (ref null func)))) (type (sub $p (array (ref $a))))",
            .invalid = "(type $p (sub (array (mut (ref null func))))) (type (sub $p (array (mut (ref $a)))))",
        },
        .{
            .valid = "(type $p (sub (array i8))) (type (sub $p (array i8)))",
            .invalid = "(type $p (sub (array i8))) (type (sub $p (array i32)))",
        },
        .{
            .valid = "(type $p (sub (func))) (type (sub $p (func)))",
            .invalid = "(type $p (func)) (type (sub $p (func)))",
        },
        .{
            .valid = "(type $p (sub (func))) (type (sub $p (func)))",
            .invalid = "(type $p (sub (struct))) (type (sub $p (func)))",
        },
    });
}

test "types are the same if their groups are" {
    const definitions =
        \\(rec (type $a (func)) (type $x (struct (field (ref null $a)))))
        \\(rec (type $b (func)) (type $y (struct (field (ref null $b)))))
        \\(rec (type $c (func)) (type $z (struct (field (ref null $a)))))
        \\(type $single (func))
        \\(func $f (type $a)) (elem declare func $f)
    ;
    try expectRules(definitions, &.{
        .{ .valid = "(func (call_ref $b (ref.func $f)))", .invalid = "(func (call_ref $c (ref.func $f)))" },
        .{ .valid = "(func (call_ref $a (ref.func $f)))", .invalid = "(func (call_ref $single (ref.func $f)))" },
        .{ .valid = "(global (ref $b) (ref.func $f))", .invalid = "(global (ref $c) (ref.func $f))" },
        .{
            .valid = "(func (param (ref $x)) (result (ref null $b)) (struct.get $y 0 (local.get 0)))",
            .invalid = "(func (param (ref $x)) (result (ref null $a)) (struct.get $z 0 (local.get 0)))",
        },
    });
}

test "all other operands are checked in modules with structs, groups and wide tables" {
    for ([_][]const u8{ "(type (struct))", "(type (array i32))", "(rec (type (func)) (type (func)))", "(table i64 1 funcref)" }) |definitions| {
        try expectRules(definitions, &.{
            .{ .valid = "(func (result i64) (i64.const 1))", .invalid = "(func (result i64) (f32.const 1))" },
            .{ .valid = "(func (drop (ref.null any)))", .invalid = "(func (drop (ref.null any)) (drop))" },
            .{
                .valid = "(func (result i32) (ref.test (ref i31) (ref.null any)))",
                .invalid = "(func (result f32) (ref.test (ref i31) (ref.null any)))",
            },
        });
    }
}

test "structs, arrays and casts" {
    const definitions =
        \\(type $s (sub (struct (field (mut i32)) (field i8)))) (type $s2 (sub $s (struct (field (mut i32)) (field i8) (field f64))))
        \\(type $a (array (mut i64))) (type $b (array i64))
        \\(type $n (struct (field i32) (field (ref null $s)))) (type $r (struct (field (ref $s)) (field i32)))
    ;
    try expectRules(definitions, &.{
        .{
            .valid = "(func (drop (struct.new_default $n)))",
            .invalid = "(func (drop (struct.new_default $r)))",
        },
        .{
            .valid = "(func (unreachable) (struct.new $r (i32.const 1)) (drop) (struct.new $r) (drop))",
            .invalid = "(func (unreachable) (struct.new $r (i64.const 1)) (drop) (struct.new $r) (drop))",
        },
        .{
            .valid = "(func (drop (struct.new $s (i32.const 1) (i32.const 2))))",
            .invalid = "(func (drop (struct.new $s (i32.const 1) (i64.const 2))))",
        },
        .{
            .valid = "(func (param (ref $s2)) (drop (struct.get_s $s 1 (local.get 0))))",
            .invalid = "(func (param (ref $s)) (drop (struct.get_s $s2 1 (local.get 0))))",
        },
        .{
            .valid = "(func (param (ref $s)) (drop (struct.get_u $s 1 (local.get 0))))",
            .invalid = "(func (param (ref $s)) (drop (struct.get $s 1 (local.get 0))))",
        },
        .{
            .valid = "(func (param (ref $a)) (array.set $a (local.get 0) (i32.const 0) (i64.const 1)))",
            .invalid = "(func (param (ref $a)) (array.set $a (local.get 0) (i32.const 0) (f64.const 1)))",
        },
        .{
            .valid = "(func (param (ref $a) (ref $b)) (array.copy $a $b (local.get 0) (i32.const 0) (local.get 1) (i32.const 0) (i32.const 1)))",
            .invalid = "(func (param (ref $a) (ref $b)) (array.copy $b $a (local.get 1) (i32.const 0) (local.get 0) (i32.const 0) (i32.const 1)))",
        },
        .{
            .valid = "(func (param anyref) (drop (ref.cast (ref $s) (local.get 0))))",
            .invalid = "(func (param externref) (drop (ref.cast (ref $s) (local.get 0))))",
        },
        .{
            .valid = "(func (param (ref null $s)) (result (ref null $s2)) (br_on_cast 0 (ref null $s) (ref null $s2) (local.get 0)) (unreachable))",
            .invalid = "(func (param (ref null $s)) (result (ref null $s2)) (br_on_cast 0 (ref null $s2) (ref null $s) (local.get 0)) (unreachable))",
        },
        .{
            .valid = "(func (param (ref null $s)) (result (ref $s)) (br_on_cast_fail 0 (ref null $s) (ref null $s2) (local.get 0)) (unreachable))",
            .invalid = "(func (param (ref null $s)) (result (ref $s)) (br_on_cast_fail 0 (ref null $s) (ref $s2) (local.get 0)) (unreachable))",
        },
        .{
            .valid = "(func (param (ref $s)) (result eqref) (local.get 0))",
            .invalid = "(func (param (ref $s)) (result (ref array)) (local.get 0))",
        },
    });
}

test "atomic operations work on a memory of one thread, except for waiting" {
    try @import("trap_order_test.zig").expectScriptPasses("atomic-unshared",
        \\(module
        \\  (memory 1 1)
        \\  (func (export "add") (param i32) (result i32) (i32.atomic.rmw.add (i32.const 8) (local.get 0)))
        \\  (func (export "load") (result i64) (i64.atomic.load (i32.const 8)))
        \\  (func (export "notify") (result i32) (memory.atomic.notify (i32.const 8) (i32.const 1)))
        \\  (func (export "wait32") (result i32) (memory.atomic.wait32 (i32.const 8) (i32.const 0) (i64.const 0)))
        \\  (func (export "wait64") (result i32) (memory.atomic.wait64 (i32.const 8) (i64.const 0) (i64.const 0))))
        \\(assert_return (invoke "add" (i32.const 5)) (i32.const 0))
        \\(assert_return (invoke "add" (i32.const 6)) (i32.const 5))
        \\(assert_return (invoke "load") (i64.const 11))
        \\(assert_return (invoke "notify") (i32.const 0))
        \\(assert_trap (invoke "wait32") "expected shared memory")
        \\(assert_trap (invoke "wait64") "expected shared memory")
    );
}

test "an indirect call tells references to different types apart" {
    try @import("trap_order_test.zig").expectScriptPasses("indirect-references",
        \\(module
        \\  (type $a (func (param i32) (result i32)))
        \\  (type $b (func (param i64) (result i64)))
        \\  (type $a2 (func (param i32) (result i32)))
        \\  (type $of-a (func (param (ref null $a)) (result i32)))
        \\  (type $of-a2 (func (param (ref null $a2)) (result i32)))
        \\  (type $of-b (func (param (ref null $b)) (result i32)))
        \\  (type $of-any (func (param funcref) (result i32)))
        \\  (table 1 1 funcref)
        \\  (elem (i32.const 0) func $f)
        \\  (func $f (type $of-a) (ref.is_null (local.get 0)))
        \\  (func (export "same") (result i32) (call_indirect (type $of-a) (ref.null $a) (i32.const 0)))
        \\  (func (export "equal") (result i32) (call_indirect (type $of-a2) (ref.null $a2) (i32.const 0)))
        \\  (func (export "other") (result i32) (call_indirect (type $of-b) (ref.null $b) (i32.const 0)))
        \\  (func (export "any") (result i32) (call_indirect (type $of-any) (ref.null func) (i32.const 0)))
        \\  (func (export "tail") (result i32) (return_call_indirect (type $of-b) (ref.null $b) (i32.const 0))))
        \\(assert_return (invoke "same") (i32.const 1))
        \\(assert_return (invoke "equal") (i32.const 1))
        \\(assert_trap (invoke "other") "indirect call type mismatch")
        \\(assert_trap (invoke "any") "indirect call type mismatch")
        \\(assert_trap (invoke "tail") "indirect call type mismatch")
    );
}

test "a module has at most 1,000,000 types" {
    const starts = [_][]const u8{
        &.{ 0xC1, 0x84, 0x3D },
        &.{ 0x01, 0x4E, 0xC1, 0x84, 0x3D }, // in a group
        &.{ 0x02, 0x4E, 0x01, 0x60, 0x00, 0x00, 0x4E, 0xC0, 0x84, 0x3D }, // in two groups
    };
    for (starts) |start| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const module = try arena.allocator().alloc(u8, 12 + (1 << 20));
        @memset(module, 0);
        @memcpy(module[0..12], "\x00asm\x01\x00\x00\x00\x01\x80\x80\x40"); // a type section of 2^20 bytes
        @memcpy(module[12..][0..start.len], start);
        try std.testing.expectError(error.TooManyTypes, wamr.loader.load(module, arena.allocator()));
    }
}

test "the loader keeps one copy of the types of a large recursion group" {
    const count = 100_000;
    // (rec (type (struct)) ...): a type section of 0x30D45 bytes with one entry.
    const start = "\x00asm\x01\x00\x00\x00\x01\xC5\x9A\x0C\x01\x4E\xA0\x8D\x06";
    const module = try std.testing.allocator.alloc(u8, start.len + 2 * count);
    defer std.testing.allocator.free(module);
    @memcpy(module[0..start.len], start);
    for (0..count) |i| module[start.len + 2 * i ..][0..2].* = .{ 0x5F, 0x00 };
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var counter: std.testing.FailingAllocator = .init(arena.allocator(), .{});
    const loaded = try wamr.loader.load(module, counter.allocator());
    try std.testing.expectEqual(count, loaded.types.len);
    try std.testing.expect(counter.allocated_bytes < 2 * count * @sizeOf(wamr.types.FuncType));
}

test "imported functions are linked by their place among the imports" {
    try @import("trap_order_test.zig").expectScriptPasses("import-places",
        \\(module (func (export "one") (result i32) (i32.const 1)) (func (export "two") (param i64) (result i32) (i32.const 2)))
        \\(register "a")
        \\(module
        \\  (import "spectest" "print" (func $print))
        \\  (import "a" "two" (func $two (param i64) (result i32)))
        \\  (import "spectest" "print_i32" (func $print_i32 (param i32)))
        \\  (import "a" "one" (func $one (result i32)))
        \\  (func (export "f") (result i32)
        \\    (call $print) (call $print_i32 (i32.const 7)) (i32.add (i32.mul (call $two (i64.const 5)) (i32.const 10)) (call $one))))
        \\(assert_return (invoke "f") (i32.const 21))
    );
}

test "an immutable global is linked where a supertype of its type is declared" {
    // For compiled code see initializers_test.zig.
    try expectModesPass(&.{.interp}, std.testing.allocator, "global-subtypes",
        \\(module
        \\  (type $super (sub (func (result i32))))
        \\  (type $middle (sub $super (func (result i32))))
        \\  (type $sub (sub $middle (func (result i32))))
        \\  (func $f (type $sub) (i32.const 5))
        \\  (global (export "sub") (ref $sub) (ref.func $f))
        \\  (global (export "variable") (mut (ref $sub)) (ref.func $f))
        \\  (global (export "func") funcref (ref.func $f))
        \\  (global (export "nofunc") nullfuncref (ref.null nofunc))
        \\  (global (export "noextern") nullexternref (ref.null noextern))
        \\  (global (export "i31") (ref i31) (ref.i31 (i32.const 7)))
        \\  (global (export "none") nullref (ref.null none)))
        \\(register "a")
        \\(module
        \\  (type $super (sub (func (result i32))))
        \\  (import "a" "sub" (global $f (ref null $super)))
        \\  (import "a" "sub" (global $any funcref))
        \\  (import "a" "nofunc" (global $nofunc (ref null $super)))
        \\  (import "a" "noextern" (global $noextern externref))
        \\  (import "a" "i31" (global $i31 i31ref))
        \\  (import "a" "none" (global $none i31ref))
        \\  (func (export "number") (result i32) (i31.get_s (global.get $i31)))
        \\  (func (export "no-number") (result i32) (i31.get_s (global.get $none)))
        \\  (func (export "functions") (result i32) (i32.or (ref.is_null (global.get $f)) (ref.is_null (global.get $any))))
        \\  (func (export "nulls") (result i32) (i32.and (ref.is_null (global.get $nofunc)) (ref.is_null (global.get $noextern)))))
        \\(assert_return (invoke "functions") (i32.const 0))
        \\(assert_return (invoke "nulls") (i32.const 1))
        \\(assert_return (invoke "number") (i32.const 7))
        \\(assert_trap (invoke "no-number") "null i31 reference")
        \\(assert_unlinkable (module (import "a" "func" (global (ref func)))) "incompatible import type")
        \\(assert_unlinkable (module (import "a" "nofunc" (global externref))) "incompatible import type")
        \\(assert_unlinkable (module (type $super (sub (func (result i32)))) (import "a" "variable" (global (mut (ref $super))))) "incompatible import type")
        \\(assert_unlinkable (module (type $other (sub (func (result i64)))) (import "a" "sub" (global (ref $other)))) "incompatible import type")
        \\(assert_unlinkable (module (import "a" "i31" (global structref))) "incompatible import type")
    );
}
