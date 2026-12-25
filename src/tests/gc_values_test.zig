//! Structs and arrays hold values of the kind that their type says, whether
//! an instruction or a constant expression made them. Also what segments hold.
//!
//! Part of the `trap_order_test.zig` binary.

const std = @import("std");

const expectModesPass = @import("trap_order_test.zig").expectModesPass;
const expectScriptPasses = @import("trap_order_test.zig").expectScriptPasses;

fn expectPasses(name: []const u8, script: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    try expectModesPass(&.{.interp}, arena.allocator(), name, script);
}

test "arrays of every number from data segments" {
    try expectPasses("arrays-from-data",
        \\(module
        \\  (type $f32s (array (mut f32))) (type $f64s (array f64)) (type $vs (array v128)) (type $i16s (array i16))
        \\  (data $d "\00\00\80\3f\00\00\00\40\00\00\40\40\00\00\80\40\00\00\00\00\00\00\f0\3f")
        \\  (func (export "f32") (result f32)
        \\    (f32.add (f32.const 1) (array.get $f32s (array.new_data $f32s $d (i32.const 0) (i32.const 4)) (i32.const 2))))
        \\  (func (export "f64") (result f64)
        \\    (f64.add (f64.const 1) (array.get $f64s (array.new_data $f64s $d (i32.const 16) (i32.const 1)) (i32.const 0))))
        \\  (func (export "v128") (result i64)
        \\    (i64x2.extract_lane 1 (array.get $vs (array.new_data $vs $d (i32.const 8) (i32.const 1)) (i32.const 0))))
        \\  (func (export "i16") (result i32)
        \\    (array.get_u $i16s (array.new_data $i16s $d (i32.const 2) (i32.const 1)) (i32.const 0)))
        \\  (func (export "init") (result f32) (local $a (ref $f32s))
        \\    (local.set $a (array.new $f32s (f32.const 9) (i32.const 3)))
        \\    (array.init_data $f32s $d (local.get $a) (i32.const 1) (i32.const 4) (i32.const 2))
        \\    (f32.add (array.get $f32s (local.get $a) (i32.const 0)) (array.get $f32s (local.get $a) (i32.const 1))))
        \\  (func (export "dropped") (param i32)
        \\    (data.drop $d) (drop (array.new_data $i16s $d (local.get 0) (i32.const 0)))))
        \\(assert_return (invoke "f32") (f32.const 4))
        \\(assert_return (invoke "f64") (f64.const 2))
        \\(assert_return (invoke "v128") (i64.const 0x3ff0000000000000))
        \\(assert_return (invoke "i16") (i32.const 0x3f80))
        \\(assert_return (invoke "init") (f32.const 11))
        \\(assert_return (invoke "dropped" (i32.const 0)))
        \\(assert_trap (invoke "dropped" (i32.const 1)) "out of bounds memory access")
    );
}

test "an active data segment is empty after the start" {
    try expectScriptPasses("active-data",
        \\(module (memory 1) (data $d (i32.const 0) "a")
        \\  (func (export "init") (param i32 i32) (memory.init $d (i32.const 0) (local.get 0) (local.get 1))))
        \\(assert_return (invoke "init" (i32.const 0) (i32.const 0)))
        \\(assert_trap (invoke "init" (i32.const 0) (i32.const 1)) "out of bounds memory access")
        \\(assert_trap (invoke "init" (i32.const 1) (i32.const 0)) "out of bounds memory access")
    );
}

test "constant expressions make the same objects as instructions" {
    try expectPasses("constant-objects",
        \\(module
        \\  (type $i31s (array i31ref)) (type $vs (array v128)) (type $box (struct (field i32)))
        \\  (type $s (struct (field exnref) (field (ref null $box)) (field v128)))
        \\  (global $i31s (ref $i31s) (array.new_default $i31s (i32.const 2)))
        \\  (global $vs (ref $vs) (array.new_default $vs (i32.const 2)))
        \\  (global $s (ref $s) (struct.new_default $s))
        \\  (func (export "i31") (result i32) (ref.is_null (array.get $i31s (global.get $i31s) (i32.const 1))))
        \\  (func (export "exn") (result i32) (ref.is_null (struct.get $s 0 (global.get $s))))
        \\  (func (export "box") (result i32) (ref.is_null (struct.get $s 1 (global.get $s))))
        \\  (func (export "v128") (result i32) (v128.any_true (v128.or
        \\    (struct.get $s 2 (global.get $s)) (array.get $vs (global.get $vs) (i32.const 1))))))
        \\(assert_return (invoke "i31") (i32.const 1))
        \\(assert_return (invoke "exn") (i32.const 1))
        \\(assert_return (invoke "box") (i32.const 1))
        \\(assert_return (invoke "v128") (i32.const 0))
    );
}

test "a reference stays what it is on the way through externref" {
    try expectPasses("conversions",
        \\(module
        \\  (type $box (struct (field i32))) (type $a (array i32))
        \\  (global $i31 externref (extern.convert_any (ref.i31 (i32.const 5))))
        \\  (global $box externref (extern.convert_any (struct.new $box (i32.const 42))))
        \\  (func $i31 (param externref) (result i32) (i31.get_u (ref.cast i31ref (any.convert_extern (local.get 0)))))
        \\  (func $box (param externref) (result i32) (struct.get $box 0 (ref.cast (ref $box) (any.convert_extern (local.get 0)))))
        \\  (func (export "i31") (result i32)
        \\    (i32.add (call $i31 (global.get $i31)) (call $i31 (extern.convert_any (ref.i31 (i32.const 6))))))
        \\  (func (export "box") (result i32)
        \\    (i32.add (call $box (global.get $box)) (call $box (extern.convert_any (struct.new $box (i32.const 1))))))
        \\  (func (export "array") (result i32)
        \\    (array.len (ref.cast (ref $a) (any.convert_extern (extern.convert_any (array.new_default $a (i32.const 3)))))))
        \\  (func (export "eq") (result i32) (ref.eq (ref.i31 (i32.const 0)) (ref.cast eqref (any.convert_extern (global.get $box)))))
        \\  (func (export "host") (param externref) (result externref) (extern.convert_any (any.convert_extern (local.get 0))))
        \\  (func (export "is_i31") (param externref) (result i32) (ref.test (ref i31) (any.convert_extern (local.get 0)))))
        \\(assert_return (invoke "i31") (i32.const 11))
        \\(assert_return (invoke "box") (i32.const 43))
        \\(assert_return (invoke "array") (i32.const 3))
        \\(assert_return (invoke "eq") (i32.const 0))
        \\(assert_return (invoke "host" (ref.extern 5)) (ref.extern 5))
        \\(assert_return (invoke "host" (ref.null extern)) (ref.null extern))
        \\(assert_return (invoke "is_i31" (ref.extern 5)) (i32.const 0))
    );
}

test "element segments hold what their expressions say" {
    try expectPasses("element-values",
        \\(module
        \\  (type $box (struct (field i32))) (type $boxes (array (mut (ref null $box))))
        \\  (global $g (ref $box) (struct.new $box (i32.const 7)))
        \\  (elem $e (ref $box) (item (global.get $g)) (item (struct.new $box (i32.const 8))))
        \\  (table $t 2 (ref null $box))
        \\  (func (export "new") (param i32) (result i32)
        \\    (struct.get $box 0 (array.get $boxes (array.new_elem $boxes $e (i32.const 0) (i32.const 2)) (local.get 0))))
        \\  (func (export "init") (result i32) (local $a (ref $boxes))
        \\    (local.set $a (array.new_default $boxes (i32.const 2)))
        \\    (array.init_elem $boxes $e (local.get $a) (i32.const 1) (i32.const 0) (i32.const 1))
        \\    (struct.get $box 0 (array.get $boxes (local.get $a) (i32.const 1))))
        \\  (func (export "table") (result i32)
        \\    (table.init $t $e (i32.const 0) (i32.const 1) (i32.const 1)) (struct.get $box 0 (table.get $t (i32.const 0))))
        \\  (func (export "dropped") (param i32)
        \\    (elem.drop $e) (drop (array.new_elem $boxes $e (i32.const 0) (local.get 0)))))
        \\(assert_return (invoke "new" (i32.const 0)) (i32.const 7))
        \\(assert_return (invoke "new" (i32.const 1)) (i32.const 8))
        \\(assert_return (invoke "init") (i32.const 7))
        \\(assert_return (invoke "table") (i32.const 8))
        \\(assert_return (invoke "dropped" (i32.const 0)))
        \\(assert_trap (invoke "dropped" (i32.const 1)) "out of bounds table access")
    );
}

test "structs and arrays stay in the instance that made them" {
    // A reference to one is an index in that instance.
    try expectPasses("one-instance",
        \\(module $m
        \\  (type $box (struct (field i32)))
        \\  (global (export "g") (ref $box) (struct.new $box (i32.const 1)))
        \\  (table (export "t") 1 anyref)
        \\  (func (export "f") (param structref))
        \\  (func (export "i31") (param i31ref)))
        \\(register "m" $m)
        \\(assert_unlinkable (module (type $box (struct (field i32))) (import "m" "g" (global (ref $box)))) "incompatible import type")
        \\(assert_unlinkable (module (import "m" "t" (table 1 anyref))) "incompatible import type")
        \\(assert_unlinkable (module (import "m" "f" (func (param structref)))) "incompatible import type")
        \\(module (import "m" "i31" (func $f (param i31ref))) (func (export "f") (call $f (ref.i31 (i32.const 1)))))
        \\(assert_return (invoke "f"))
    );
}

test "function references in GC values and exceptions retain their instance" {
    try expectPasses("gc-function-owners",
        \\(module $a
        \\  (type $t (func (result i32)))
        \\  (memory 1)
        \\  (data (i32.const 0) "\05\00\00\00")
        \\  (func $f (type $t) (result i32) (i32.load (i32.const 0)))
        \\  (elem declare func $f)
        \\  (global (export "f") (ref $t) (ref.func $f)))
        \\(register "a" $a)
        \\(module
        \\  (type $t (func (result i32)))
        \\  (type $s (struct (field (ref $t))))
        \\  (type $a (array (mut (ref $t))))
        \\  (import "a" "f" (global $foreign (ref $t)))
        \\  (memory 1)
        \\  (data (i32.const 0) "\07\00\00\00")
        \\  (func $local (type $t) (result i32) (i32.load (i32.const 0)))
        \\  (elem declare func $local)
        \\  (func (export "struct") (result i32) (local $v (ref $s))
        \\    (local.set $v (struct.new $s (ref.func $local)))
        \\    (drop (global.get $foreign))
        \\    (call_ref $t (struct.get $s 0 (local.get $v))))
        \\  (func (export "array") (result i32) (local $v (ref $a))
        \\    (local.set $v (array.new_fixed $a 1 (ref.func $local)))
        \\    (drop (global.get $foreign))
        \\    (call_ref $t (array.get $a (local.get $v) (i32.const 0))))
        \\(assert_return (invoke "struct") (i32.const 7))
        \\(assert_return (invoke "array") (i32.const 7))
    );
}
