//! Indices that need more than 32 bits: every access through a memory64 or
//! table64 index beyond the end traps, also when its low half is in bounds.
//!
//! Part of the `trap_order_test.zig` binary.

const std = @import("std");
const wamr = @import("wamr");
const aot_harness = @import("aot_harness.zig");
const aot_runtime = wamr.aot_runtime;
const AotModule = wamr.aot_loader.AotModule;

const expectScriptPasses = @import("trap_order_test.zig").expectScriptPasses;
const expectModesPass = @import("trap_order_test.zig").expectModesPass;

test "memory64: loads and stores keep all address bits" {
    try expectScriptPasses("memory64-access",
        \\(module
        \\  (memory i64 1 1)
        \\  (func (export "load") (param i64) (result i64) (i64.load (local.get 0)))
        \\  (func (export "load8") (param i64) (result i32) (i32.load8_u (local.get 0)))
        \\  (func (export "load+8") (param i64) (result i64) (i64.load offset=8 (local.get 0)))
        \\  (func (export "load+4G") (param i64) (result i64) (i64.load offset=4294967296 (local.get 0)))
        \\  (func (export "load+max") (param i64) (result i64) (i64.load offset=0xfffffffffffffff8 (local.get 0)))
        \\  (func (export "sum") (param i64 i64) (result i64) (i64.load (i64.add (local.get 0) (local.get 1))))
        \\  (func (export "twice") (param i64) (result i64)
        \\    (i64.add (i64.load offset=8 (local.get 0)) (i64.load (local.get 0))))
        \\  (func (export "constant") (result i64) (i64.load (i64.const 0x100000000)))
        \\  (func (export "store") (param i64) (i64.store (local.get 0) (i64.const 7)))
        \\  (func (export "store8") (param i64) (i32.store8 offset=1 (local.get 0) (i32.const 7)))
        \\  (func (export "unreachable") (param i64) (result i64)
        \\    (block $x (br $x) (drop (i64.load offset=0x8000000000 (local.get 0)))) (local.get 0)))
        \\(assert_return (invoke "store" (i64.const 0)))
        \\(assert_return (invoke "load" (i64.const 0)) (i64.const 7))
        \\(assert_return (invoke "sum" (i64.const 0x100000008) (i64.const -0x100000008)) (i64.const 7))
        \\(assert_return (invoke "unreachable" (i64.const 5)) (i64.const 5))
        \\(assert_trap (invoke "load" (i64.const 0x100000000)) "out of bounds memory access")
        \\(assert_trap (invoke "load" (i64.const 0x7fffffff00000000)) "out of bounds memory access")
        \\(assert_trap (invoke "load" (i64.const -8)) "out of bounds memory access")
        \\(assert_trap (invoke "load8" (i64.const 0x100000000)) "out of bounds memory access")
        \\(assert_trap (invoke "load8" (i64.const -1)) "out of bounds memory access")
        \\(assert_trap (invoke "load+8" (i64.const -8)) "out of bounds memory access")
        \\(assert_trap (invoke "load+4G" (i64.const 0)) "out of bounds memory access")
        \\(assert_trap (invoke "load+4G" (i64.const -0x100000000)) "out of bounds memory access")
        \\(assert_trap (invoke "load+max" (i64.const 8)) "out of bounds memory access")
        \\(assert_trap (invoke "sum" (i64.const 0x80000000) (i64.const 0x80000000)) "out of bounds memory access")
        \\(assert_trap (invoke "twice" (i64.const -8)) "out of bounds memory access")
        \\(assert_trap (invoke "constant") "out of bounds memory access")
        \\(assert_trap (invoke "store" (i64.const 0x100000000)) "out of bounds memory access")
        \\(assert_trap (invoke "store8" (i64.const 0xffffffff)) "out of bounds memory access")
        \\(assert_trap (invoke "store8" (i64.const -1)) "out of bounds memory access")
        \\(assert_return (invoke "load" (i64.const 0)) (i64.const 7))
    );
}

test "memory64: vectors, sizes and bulk operations keep all bits" {
    try expectScriptPasses("memory64-bulk",
        \\(module
        \\  (memory i64 1 3)
        \\  (data $d "abcd")
        \\  (func (export "v128.load") (param i64) (result v128) (v128.load (local.get 0)))
        \\  (func (export "v128.load+4G") (param i64) (result v128) (v128.load offset=4294967296 (local.get 0)))
        \\  (func (export "v128.store") (param i64) (v128.store (local.get 0) (v128.const i64x2 1 2)))
        \\  (func (export "splat") (param i64) (result v128) (v128.load8_splat (local.get 0)))
        \\  (func (export "lane") (param i64) (v128.store8_lane 0 (local.get 0) (v128.const i64x2 1 2)))
        \\  (func (export "size") (result i64) (memory.size))
        \\  (func (export "grow") (param i64) (result i64) (memory.grow (local.get 0)))
        \\  (func (export "fill") (param i64 i64) (memory.fill (local.get 0) (i32.const 1) (local.get 1)))
        \\  (func (export "copy") (param i64 i64 i64) (memory.copy (local.get 0) (local.get 1) (local.get 2)))
        \\  (func (export "init") (param i64) (memory.init $d (local.get 0) (i32.const 0) (i32.const 1))))
        \\(assert_trap (invoke "v128.load" (i64.const 0x100000000)) "out of bounds memory access")
        \\(assert_trap (invoke "v128.load+4G" (i64.const 0)) "out of bounds memory access")
        \\(assert_trap (invoke "v128.store" (i64.const 0x100000000)) "out of bounds memory access")
        \\(assert_trap (invoke "splat" (i64.const 0x100000000)) "out of bounds memory access")
        \\(assert_trap (invoke "lane" (i64.const 0x100000000)) "out of bounds memory access")
        \\(assert_return (invoke "grow" (i64.const 0x100000001)) (i64.const -1))
        \\(assert_return (invoke "grow" (i64.const 1)) (i64.const 1))
        \\(assert_return (invoke "size") (i64.const 2))
        \\(assert_trap (invoke "fill" (i64.const 0x100000000) (i64.const 1)) "out of bounds memory access")
        \\(assert_trap (invoke "fill" (i64.const 0) (i64.const 0x100000000)) "out of bounds memory access")
        \\(assert_trap (invoke "copy" (i64.const 0x100000000) (i64.const 0) (i64.const 1)) "out of bounds memory access")
        \\(assert_trap (invoke "copy" (i64.const 0) (i64.const 0x100000000) (i64.const 1)) "out of bounds memory access")
        \\(assert_trap (invoke "copy" (i64.const 0) (i64.const 0) (i64.const 0x100000000)) "out of bounds memory access")
        \\(assert_trap (invoke "init" (i64.const 0x100000000)) "out of bounds memory access")
        \\(assert_return (invoke "v128.load" (i64.const 0)) (v128.const i64x2 0 0))
        \\(assert_return (invoke "init" (i64.const 1)))
        \\(assert_return (invoke "copy" (i64.const 2) (i64.const 1) (i64.const 1)))
        \\(assert_return (invoke "fill" (i64.const 0) (i64.const 1)))
        \\(assert_return (invoke "v128.load" (i64.const 0)) (v128.const i64x2 0x616101 0))
    );
}

test "memory64: atomics keep all address bits" {
    // The WABT text parser cannot spell atomics, so this is the binary of:
    //   (module (memory i64 1 1 shared)
    //     (func (export "load") (param i64) (result i64) (i64.atomic.load offset=8 (local.get 0)))
    //     (func (export "store") (param i64) (i64.atomic.store (local.get 0) (i64.const 7)))
    //     (func (export "add") (param i64) (result i64)
    //       (i64.atomic.rmw.add offset=0x100000000 (local.get 0) (i64.const 1)))
    //     (func (export "notify") (param i64) (result i32)
    //       (memory.atomic.notify (local.get 0) (i32.const 1)))
    //     (func (export "wait") (param i64) (result i32)
    //       (memory.atomic.wait64 offset=8 (local.get 0) (i64.const 1) (i64.const 0))))
    try expectScriptPasses("memory64-atomics",
        \\(module binary
        \\  "\00\61\73\6d\01\00\00\00\01\0f\03\60\01\7e\01\7e\60\01\7e\00\60\01\7e\01\7f\03\06\05\00\01\00\02"
        \\  "\02\05\04\01\07\01\01\07\26\05\04\6c\6f\61\64\00\00\05\73\74\6f\72\65\00\01\03\61\64\64\00\02\06"
        \\  "\6e\6f\74\69\66\79\00\03\04\77\61\69\74\00\04\0a\3c\05\08\00\20\00\fe\11\03\08\0b\0a\00\20\00\42"
        \\  "\07\fe\18\03\00\0b\0e\00\20\00\42\01\fe\1f\03\80\80\80\80\10\0b\0a\00\20\00\41\01\fe\00\02\00\0b"
        \\  "\0c\00\20\00\42\01\42\00\fe\02\03\08\0b")
        \\(assert_return (invoke "store" (i64.const 8)))
        \\(assert_return (invoke "load" (i64.const 0)) (i64.const 7))
        \\(assert_return (invoke "notify" (i64.const 8)) (i32.const 0))
        \\(assert_return (invoke "wait" (i64.const 0)) (i32.const 1))
        \\(assert_trap (invoke "load" (i64.const -8)) "out of bounds memory access")
        \\(assert_trap (invoke "load" (i64.const 0x100000000)) "out of bounds memory access")
        \\(assert_trap (invoke "load" (i64.const 0x100000004)) "unaligned atomic")
        \\(assert_trap (invoke "store" (i64.const 0x100000008)) "out of bounds memory access")
        \\(assert_trap (invoke "add" (i64.const 0)) "out of bounds memory access")
        \\(assert_trap (invoke "add" (i64.const -0x100000000)) "out of bounds memory access")
        \\(assert_trap (invoke "add" (i64.const -0xFFFFFFFC)) "unaligned atomic")
        \\(assert_trap (invoke "notify" (i64.const 0x100000000)) "out of bounds memory access")
        \\(assert_trap (invoke "wait" (i64.const -8)) "out of bounds memory access")
        \\(assert_trap (invoke "wait" (i64.const 0x100000000)) "out of bounds memory access")
    );
}

test "static offsets must fit the address type of the memory" {
    const module = "\x00asm\x01\x00\x00\x00" ++ "\x01\x04\x01\x60\x00\x00" ++ "\x03\x02\x01\x00" ++ "\x05\x03\x01\x00\x01";
    const offset = "\x80\x80\x80\x80\x10"; // 2^32
    inline for (.{
        module ++ "\x0a\x0e\x01\x0c\x00\x41\x00\x28\x02" ++ offset ++ "\x1a\x0b", // i32.load
        module ++ "\x0a\x0f\x01\x0d\x00\x41\x00\xfd\x00\x04" ++ offset ++ "\x1a\x0b", // v128.load
    }) |wasm| {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        try std.testing.expectError(error.Overflow, wamr.loader.load(wasm, arena.allocator()));
    }
}

test "table64: indices keep all bits" {
    try expectScriptPasses("table64",
        \\(module
        \\  (type $f (func (result i32)))
        \\  (table $t i64 2 5 funcref)
        \\  (func $seven (type $f) (i32.const 7))
        \\  (elem declare func $seven)
        \\  (func (export "set") (param i64) (table.set $t (local.get 0) (ref.func $seven)))
        \\  (func (export "null") (param i64) (result i32) (ref.is_null (table.get $t (local.get 0))))
        \\  (func (export "call") (param i64) (result i32) (call_indirect $t (type $f) (local.get 0)))
        \\  (func (export "grow") (param i64) (result i64) (table.grow $t (ref.null func) (local.get 0)))
        \\  (func (export "size") (result i64) (table.size $t)))
        \\(assert_trap (invoke "set" (i64.const 0x100000000)) "out of bounds table access")
        \\(assert_return (invoke "null" (i64.const 0)) (i32.const 1))
        \\(assert_return (invoke "set" (i64.const 1)))
        \\(assert_return (invoke "call" (i64.const 1)) (i32.const 7))
        \\(assert_trap (invoke "call" (i64.const 0x100000001)) "undefined element")
        \\(assert_trap (invoke "null" (i64.const 0x100000001)) "out of bounds table access")
        \\(assert_return (invoke "grow" (i64.const 0x100000001)) (i64.const -1))
        \\(assert_return (invoke "grow" (i64.const 1)) (i64.const 2))
        \\(assert_return (invoke "size") (i64.const 3))
    );
}

test "copies between 32-bit and 64-bit memories and tables count in 32 bits" {
    try expectModesPass(&.{.interp}, std.testing.allocator, "mixed-copies",
        \\(module
        \\  (memory $wide i64 1) (memory $narrow 1)
        \\  (data (memory $narrow) (i32.const 4) "abcd")
        \\  (table $far i64 4 funcref) (table $near 4 funcref)
        \\  (func $f)
        \\  (elem (table $near) (i32.const 1) func $f)
        \\  (func (export "widen") (param i64 i32 i32) (memory.copy $wide $narrow (local.get 0) (local.get 1) (local.get 2)))
        \\  (func (export "narrow") (param i32 i64 i32) (memory.copy $narrow $wide (local.get 0) (local.get 1) (local.get 2)))
        \\  (func (export "wide") (param i64) (result i32) (i32.load $wide (local.get 0)))
        \\  (func (export "near") (param i32) (result i32) (i32.load $narrow (local.get 0)))
        \\  (func (export "copy") (param i64 i32 i32) (table.copy $far $near (local.get 0) (local.get 1) (local.get 2)))
        \\  (func (export "is_null") (param i64) (result i32) (ref.is_null (table.get $far (local.get 0)))))
        \\(assert_return (invoke "widen" (i64.const 8) (i32.const 4) (i32.const 4)))
        \\(assert_return (invoke "wide" (i64.const 8)) (i32.const 0x64636261))
        \\(assert_return (invoke "narrow" (i32.const 0) (i64.const 9) (i32.const 2)))
        \\(assert_return (invoke "near" (i32.const 0)) (i32.const 0x6362))
        \\(assert_trap (invoke "narrow" (i32.const 0) (i64.const 0x100000000) (i32.const 1)) "out of bounds memory access")
        \\(assert_trap (invoke "widen" (i64.const 0) (i32.const -1) (i32.const 1)) "out of bounds memory access")
        \\(assert_return (invoke "copy" (i64.const 2) (i32.const 1) (i32.const 1)))
        \\(assert_return (invoke "is_null" (i64.const 2)) (i32.const 0))
        \\(assert_return (invoke "is_null" (i64.const 1)) (i32.const 1))
    );
}

test "compiled code takes element offsets and maxima of 64 bits" {
    try expectModesPass(&.{ .interp, .aot }, std.testing.allocator, "wide-limits",
        \\(module
        \\  (type $f (func (result i32)))
        \\  (memory i64 1 0x1000000000000)
        \\  (table $t i64 3 0x100000001 funcref)
        \\  (func $seven (result i32) (i32.const 7))
        \\  (elem (table $t) (i64.const 1) func $seven)
        \\  (func (export "call") (param i64) (result i32) (call_indirect $t (type $f) (local.get 0)))
        \\  (func (export "grow") (param i64) (result i64) (memory.grow (local.get 0))))
        \\(assert_return (invoke "call" (i64.const 1)) (i32.const 7))
        \\(assert_trap (invoke "call" (i64.const 0)) "uninitialized element")
        \\(assert_trap (invoke "call" (i64.const 3)) "undefined element")
        \\(assert_return (invoke "grow" (i64.const 1)) (i64.const 1))
    );
}

test "memory64: active segments with 64-bit offsets" {
    try expectScriptPasses("memory64-segments",
        \\(module
        \\  (memory i64 1)
        \\  (table $t i64 3 funcref)
        \\  (type $f (func (result i32)))
        \\  (global $g i64 (i64.const 1))
        \\  (func $seven (type $f) (i32.const 7))
        \\  (data (i64.const 2) "a")
        \\  (data (global.get $g) "b")
        \\  (elem (table $t) (i64.const 2) func $seven)
        \\  (func (export "load") (result i32) (i32.load (i64.const 0)))
        \\  (func (export "call") (result i32) (call_indirect $t (type $f) (i64.const 2))))
        \\(assert_return (invoke "load") (i32.const 0x616200))
        \\(assert_return (invoke "call") (i32.const 7))
        \\(assert_trap (module (memory i64 1) (data (i64.const 0x100000000) "a")) "out of bounds memory access")
    );
}

test "memory64: the last page below 4 GiB cannot be allocated" {
    // An address beyond 32 bits is compiled as one in that page.
    try expectScriptPasses("memory64-last-page",
        \\(module
        \\  (memory i64 1)
        \\  (func (export "grow") (param i64) (result i64) (memory.grow (local.get 0)))
        \\  (func (export "load") (param i64) (result i32) (i32.load8_u (local.get 0))))
        \\(assert_return (invoke "grow" (i64.const 65535)) (i64.const -1))
        \\(assert_trap (invoke "load" (i64.const 0x100000000)) "out of bounds memory access")
    );
}

test "imports have the index type that the module declares" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const wide: AotModule = .{
        .memories = &.{.{ .limits = .{ .min = 1, .max = 1 }, .is_memory64 = true }},
        .tables = &.{.{ .elem_type = .funcref, .limits = .{ .min = 1, .max = 1 }, .is_table64 = true }},
    };
    const narrow: AotModule = .{
        .memories = &.{.{ .limits = .{ .min = 1, .max = 1 } }},
        .tables = &.{.{ .elem_type = .funcref, .limits = .{ .min = 1, .max = 1 } }},
    };
    for ([_]*const AotModule{ &wide, &narrow }) |exporter| {
        const from = try aot_runtime.instantiate(exporter, std.testing.allocator);
        defer aot_runtime.destroy(from);
        for ([_]bool{ true, false }) |is64| {
            const tables: AotModule = .{ .imported_tables = &.{.{ .module_name = "", .name = "", .elem_type = .funcref, .min = 1, .max = 1, .is64 = is64 }} };
            const memories: AotModule = .{ .imported_memories = &.{.{ .module_name = "", .name = "", .min = 1, .max = 1, .is64 = is64 }} };
            const linked = [_]anyerror!*aot_runtime.AotInstance{
                aot_runtime.instantiateWithOverrides(&tables, std.testing.allocator, &.{from.tables[0]}, &.{}, &.{}, &.{}, &.{}),
                aot_runtime.instantiateWithOverrides(&memories, std.testing.allocator, &.{}, &.{from.memories[0]}, &.{}, &.{}, &.{}),
            };
            for (linked) |result| {
                if (is64 == (exporter == &wide)) aot_runtime.destroy(try result) else try std.testing.expectError(error.IncompatibleImport, result);
            }
        }
    }
}
