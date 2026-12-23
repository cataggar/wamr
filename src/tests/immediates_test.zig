//! Code that is stepped over without being executed: the end of a block has to
//! be found, and unreachable instructions skipped, whatever values the bytes
//! of an immediate have.
//!
//! Part of the `trap_order_test.zig` binary.

const std = @import("std");

const trap_order = @import("trap_order_test.zig");
const expectScriptPasses = trap_order.expectScriptPasses;

test "a memory index is not read as an instruction" {
    // Offset 11 has the value of `end`, 5 that of `else`.
    try trap_order.expectModesPass(&.{.interp}, std.testing.allocator, "multi-memory-blocks",
        \\(module
        \\  (memory $a 1) (memory $b 1)
        \\  (data (memory $b) (i32.const 5) "\2a\00\00\00\00\00\2b")
        \\  (func (export "block") (param i32) (result i32) (local $r i32)
        \\    (block $x
        \\      (local.set $r (i32.load8_u $b offset=11 (i32.const 0)))
        \\      (br_if $x (local.get 0))
        \\      (local.set $r (i32.const 7)))
        \\    (local.get $r))
        \\  (func (export "if") (param i32) (result i32)
        \\    (if (result i32) (local.get 0)
        \\      (then (i32.load8_u $b offset=5 (i32.const 0)))
        \\      (else (i32.const 7)))))
        \\(assert_return (invoke "block" (i32.const 1)) (i32.const 43))
        \\(assert_return (invoke "block" (i32.const 0)) (i32.const 7))
        \\(assert_return (invoke "if" (i32.const 1)) (i32.const 42))
        \\(assert_return (invoke "if" (i32.const 0)) (i32.const 7))
    );
}

fn expectSkipped(comptime name: []const u8, comptime definitions: []const u8, comptime body: []const u8) !void {
    try expectScriptPasses(name, "(module (memory 1) " ++ definitions ++
        \\ (func (export "run") (param i32) (result i32) (local $r i32)
        \\   (block $x
        \\     (br_if $x (i32.eqz (local.get 0)))
        \\     (local.set $r (i32.const 5))
        \\     (br $x)
    ++ body ++
        \\     (local.set $r (i32.const 6)))
        \\   (i32.add (local.get $r) (i32.const 100))))
        \\(assert_return (invoke "run" (i32.const 0)) (i32.const 100))
        \\(assert_return (invoke "run" (i32.const 1)) (i32.const 105))
    );
}

// Index 11 has the value of `end`, index 2 that of `block`.
const twelve_types = "(type (func))" ++ "(type (func (param i32)))" ++ "(type (func (param i64)))" ++
    "(type (func (param f32)))" ++ "(type (func (param f64)))" ++ "(type (func (result i32)))" ++
    "(type (func (result i64)))" ++ "(type (func (result f32)))" ++ "(type (func (result f64)))" ++
    "(type (func (param i32 i32)))" ++ "(type (func (param i32 i64)))" ++ "(type (func (param i64 i32)))";

test "unreachable bulk memory instructions are skipped" {
    const segment = "(data \"a\")";
    try expectSkipped("dead-bulk", segment ++ segment ++ segment ++ segment ++ segment ++ segment ++
        segment ++ segment ++ segment ++ segment ++ segment ++ segment,
        \\ (data.drop 11) (memory.init 2 (i32.const 0) (i32.const 0) (i32.const 0))
    );
}

test "a select of typed references is skipped and executed" {
    // Assembled elsewhere: the bundled assembler writes no index after `ref null`.
    //   (func (export "run") (param i32) (result i32) (local $r i32)
    //     (block $x
    //       (br_if $x (i32.eqz (local.get 0)))
    //       (local.set $r (i32.const 5))
    //       (br $x)
    //       (drop (select (result (ref null 11)) (ref.null 11) (ref.null 11) (i32.const 1)))
    //       (local.set $r (i32.const 6)))
    //     (i32.add (local.get $r) (i32.const 100)))
    //   (func (export "select") (param i32) (result i32)
    //     (ref.is_null (select (result (ref null 11)) (ref.null 11) (ref.null 11) (local.get 0))))
    try expectScriptPasses("typed-select",
        \\(module binary
        \\  "\00\61\73\6d\01\00\00\00\01\38\0d\60\00\00\60\01\7f\00\60\01\7e\00\60\01\7d\00\60\01\7c\00\60\00"
        \\  "\01\7f\60\00\01\7e\60\00\01\7d\60\00\01\7c\60\02\7f\7f\00\60\02\7f\7e\00\60\02\7e\7f\00\60\01\7f"
        \\  "\01\7f\03\03\02\0c\0c\07\10\02\03\72\75\6e\00\00\06\73\65\6c\65\63\74\00\01\0a\37\02\27\01\01\7f"
        \\  "\02\40\20\00\45\0d\00\41\05\21\01\0c\00\d0\0b\d0\0b\41\01\1c\01\63\0b\1a\41\06\21\01\0b\20\01\41"
        \\  "\e4\00\6a\0b\0d\00\d0\0b\d0\0b\20\00\1c\01\63\0b\d1\0b"
        \\)
        \\(assert_return (invoke "run" (i32.const 0)) (i32.const 100))
        \\(assert_return (invoke "run" (i32.const 1)) (i32.const 105))
        \\(assert_return (invoke "select" (i32.const 1)) (i32.const 1))
    );
}

test "unreachable GC instructions are skipped" {
    try expectSkipped("dead-gc", twelve_types,
        \\ (drop (ref.i31 (i32.const 11))) (drop (ref.test (ref 11) (ref.null 11)))
    );
}

test "functions named by table and global initializers are declared" {
    // The bundled assembler leaks the first table's initializer.
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    try trap_order.expectModesPass(&.{.interp}, arena.allocator(), "declared-by-initializers",
        \\(module
        \\  (type $t (func (result i32)))
        \\  (table 2 (ref $t) (ref.func $five))
        \\  (func $five (type $t) (i32.const 5))
        \\  (func (export "f") (result i32) (call_ref $t (ref.func $five))))
        \\(assert_return (invoke "f") (i32.const 5))
        \\(module
        \\  (type $t (func (result i32)))
        \\  (type $s (struct (field (ref $t))))
        \\  (global (ref $s) (struct.new $s (ref.func $five)))
        \\  (func $five (type $t) (i32.const 5))
        \\  (func (export "f") (result i32) (call_ref $t (ref.func $five))))
        \\(assert_return (invoke "f") (i32.const 5))
        \\(module
        \\  (type $t (func (result i32)))
        \\  (type $s (struct (field (ref $t))))
        \\  (elem (ref $s) (item (struct.new $s (ref.func $five))))
        \\  (func $five (type $t) (i32.const 5))
        \\  (func (export "f") (result i32) (call_ref $t (ref.func $five))))
        \\(assert_return (invoke "f") (i32.const 5))
    );
}

test "a memory access can name the first memory and have a long offset" {
    // (i32.store 0 offset=4 (i32.const 0) (i32.const 7))
    // (i32x4.extract_lane 0 (v128.load 0 offset=4 (i32.const 0)))
    // Both have the index in the operand; the offsets take 10 and 7 bytes.
    try expectScriptPasses("memory-operands",
        \\(module binary
        \\  "\00\61\73\6d\01\00\00\00\01\05\01\60\00\01\7f\03\02\01\00\05\03\01\00\01\07\05\01\01\66\00\00"
        \\  "\0a\25\01\23\00\41\00\41\07\36\42\00\84\80\80\80\80\80\80\80\80\00"
        \\  "\41\00\fd\00\42\00\84\80\80\80\80\80\00\fd\1b\00\0b"
        \\)
        \\(assert_return (invoke "f") (i32.const 7))
    );
}

test "code behind an unreachable block is unreachable, too" {
    try expectScriptPasses("dead-blocks",
        \\(module
        \\  (func (export "tee") (param i32) (result i32) (unreachable) (block) (local.tee 0))
        \\  (func (export "skipped") (param i32) (result i32)
        \\    (block $x
        \\      (br $x)
        \\      (if (then (nop)) (else (nop)))
        \\      (local.set 0 (i32.const 9))
        \\      (loop (br $x))
        \\      (local.set 0 (i32.const 8)))
        \\    (local.get 0))
        \\  (func (export "arm") (param i32) (result i32)
        \\    (if (result i32) (local.get 0)
        \\      (then (return (i32.const 1)) (block))
        \\      (else (i32.const 2)))))
        \\(assert_trap (invoke "tee" (i32.const 1)) "unreachable")
        \\(assert_return (invoke "skipped" (i32.const 5)) (i32.const 5))
        \\(assert_return (invoke "arm" (i32.const 1)) (i32.const 1))
        \\(assert_return (invoke "arm" (i32.const 0)) (i32.const 2))
    );
}
