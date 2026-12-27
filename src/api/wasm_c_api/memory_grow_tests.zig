//! Growing a memory from the host or from the interpreter while compiled code
//! runs keeps that code, at every index of the memory, on its current base
//! and length.

const std = @import("std");
const builtin = @import("builtin");
const config = @import("../../config.zig");
const c_types = @import("c_types.zig");
const vec = @import("vec.zig");
const refs = @import("refs.zig");
const types = @import("types.zig");
const engine = @import("engine.zig");
const externs = @import("externs.zig");
const func = @import("func.zig");
const instance = @import("instance.zig");
const module = @import("module.zig");
const ext = @import("ext.zig");

const testing = std.testing;

/// (module
///   (import "env" "grow" (func $grow (param i32)))
///   (memory (export "m0") 1 3)
///   (memory (export "m1") 1 3)
///   (func (export "after_grow0") (result i32)
///     (call $grow (i32.const 0))
///     (i32.or (i32.shl (i32.load8_u 0 (i32.const 0)) (i32.const 8)) (i32.load8_u 1 (i32.const 0))))
///   (func (export "after_grow1") (result i32)
///     (call $grow (i32.const 1))
///     (i32.or (i32.load8_u 1 (i32.const 65536))
///       (i32.or (i32.shl (memory.size 1) (i32.const 8)) (i32.shl (memory.size 0) (i32.const 16)))))
///   (func (export "load0") (param i32) (result i32) (i32.load8_u 0 (local.get 0))))
const two_memories_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0e, 0x03, 0x60,
    0x01, 0x7f, 0x00, 0x60, 0x00, 0x01, 0x7f, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x02, 0x0c, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x04, 0x67, 0x72, 0x6f, 0x77,
    0x00, 0x00, 0x03, 0x04, 0x03, 0x01, 0x01, 0x02, 0x05, 0x07, 0x02, 0x01,
    0x01, 0x03, 0x01, 0x01, 0x03, 0x07, 0x2f, 0x05, 0x02, 0x6d, 0x30, 0x02,
    0x00, 0x02, 0x6d, 0x31, 0x02, 0x01, 0x0b, 0x61, 0x66, 0x74, 0x65, 0x72,
    0x5f, 0x67, 0x72, 0x6f, 0x77, 0x30, 0x00, 0x01, 0x0b, 0x61, 0x66, 0x74,
    0x65, 0x72, 0x5f, 0x67, 0x72, 0x6f, 0x77, 0x31, 0x00, 0x02, 0x05, 0x6c,
    0x6f, 0x61, 0x64, 0x30, 0x00, 0x03, 0x0a, 0x3a, 0x03, 0x15, 0x00, 0x41,
    0x00, 0x10, 0x00, 0x41, 0x00, 0x2d, 0x00, 0x00, 0x41, 0x08, 0x74, 0x41,
    0x00, 0x2d, 0x40, 0x01, 0x00, 0x72, 0x0b, 0x1a, 0x00, 0x41, 0x01, 0x10,
    0x00, 0x41, 0x80, 0x80, 0x04, 0x2d, 0x40, 0x01, 0x00, 0x3f, 0x01, 0x41,
    0x08, 0x74, 0x3f, 0x00, 0x41, 0x10, 0x74, 0x72, 0x72, 0x0b, 0x07, 0x00,
    0x20, 0x00, 0x2d, 0x00, 0x00, 0x0b,
};

/// (module
///   (memory (export "m") 1 3)
///   (func (export "grow") (param i32) (result i32)
///     (local $old i32)
///     (local.set $old (memory.grow (local.get 0)))
///     (i32.store8 (i32.const 65536) (i32.const 0x44))
///     (local.get $old)))
const owner_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60,
    0x01, 0x7f, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x05, 0x04, 0x01, 0x01,
    0x01, 0x03, 0x07, 0x0c, 0x02, 0x01, 0x6d, 0x02, 0x00, 0x04, 0x67, 0x72,
    0x6f, 0x77, 0x00, 0x00, 0x0a, 0x18, 0x01, 0x16, 0x01, 0x01, 0x7f, 0x20,
    0x00, 0x40, 0x00, 0x21, 0x01, 0x41, 0x80, 0x80, 0x04, 0x41, 0xc4, 0x00,
    0x3a, 0x00, 0x00, 0x20, 0x01, 0x0b,
};

/// (module
///   (import "a" "grow" (func $grow (param i32) (result i32)))
///   (import "a" "m" (memory 1 3))
///   (import "a" "m" (memory 1 3))
///   (func (export "after_grow") (result i32)
///     (drop (call $grow (i32.const 1)))
///     (i32.or
///       (i32.or (i32.load8_u 0 (i32.const 65536)) (i32.shl (i32.load8_u 1 (i32.const 65536)) (i32.const 8)))
///       (i32.or (i32.shl (memory.size 0) (i32.const 16)) (i32.shl (memory.size 1) (i32.const 24))))))
const imported_twice_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0a, 0x02, 0x60,
    0x01, 0x7f, 0x01, 0x7f, 0x60, 0x00, 0x01, 0x7f, 0x02, 0x1a, 0x03, 0x01,
    0x61, 0x04, 0x67, 0x72, 0x6f, 0x77, 0x00, 0x00, 0x01, 0x61, 0x01, 0x6d,
    0x02, 0x01, 0x01, 0x03, 0x01, 0x61, 0x01, 0x6d, 0x02, 0x01, 0x01, 0x03,
    0x03, 0x02, 0x01, 0x01, 0x07, 0x0e, 0x01, 0x0a, 0x61, 0x66, 0x74, 0x65,
    0x72, 0x5f, 0x67, 0x72, 0x6f, 0x77, 0x00, 0x01, 0x0a, 0x28, 0x01, 0x26,
    0x00, 0x41, 0x01, 0x10, 0x00, 0x1a, 0x41, 0x80, 0x80, 0x04, 0x2d, 0x00,
    0x00, 0x41, 0x80, 0x80, 0x04, 0x2d, 0x40, 0x01, 0x00, 0x41, 0x08, 0x74,
    0x72, 0x3f, 0x00, 0x41, 0x10, 0x74, 0x3f, 0x01, 0x41, 0x18, 0x74, 0x72,
    0x72, 0x0b,
};

/// Calls an exported function on i32 arguments that returns an i32; null if it traps.
fn callI32(f: *c_types.WasmFunc, args: []const i32) ?i32 {
    var arg_vals: [2]c_types.WasmVal = undefined;
    for (args, 0..) |arg, i| arg_vals[i] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = arg } };
    var res = [_]c_types.WasmVal{.{}};
    var arg_vec = c_types.WasmValVec{ .size = args.len, .data = &arg_vals };
    var res_vec = c_types.WasmValVec{ .size = 1, .data = &res };
    if (func.wasm_func_call(f, &arg_vec, &res_vec)) |trap| {
        refs.wasm_trap_delete(trap);
        return null;
    }
    return res[0].of.i32;
}

/// The host import that grows memory 1 of the instance that calls it.
const HostGrow = struct {
    var memory: ?*c_types.WasmMemory = null;

    fn grow(args: ?*const c_types.WasmValVec, _: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
        const delta: u32 = @bitCast(args.?.data.?[0].of.i32);
        if (externs.wasm_memory_grow(memory.?, delta) and delta > 0) externs.wasm_memory_data(memory.?).?[65536] = 0x33;
        return null;
    }
};

test "wasm-c-api: the host grows one of two memories while compiled code runs" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm = try aot_compile.compileCoreWasm(testing.allocator, &two_memories_wasm, .{});
    defer testing.allocator.free(cwasm);
    for ([_]c_types.WamrBackend{ .aot, .jit }) |backend| {
        if (backend == .jit and !config.jit) continue;
        const cfg = engine.wasm_config_new() orelse return error.TestUnexpectedResult;
        ext.wamr_config_set_backend(cfg, @backingInt(backend));
        const eng = engine.wasm_engine_new_with_config(cfg) orelse return error.TestUnexpectedResult;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng) orelse return error.TestUnexpectedResult;
        defer engine.wasm_store_delete(store);

        var bytes: c_types.WasmByteVec = .{};
        if (backend == .aot) vec.wasm_byte_vec_new(&bytes, cwasm.len, cwasm.ptr) else vec.wasm_byte_vec_new(&bytes, two_memories_wasm.len, &two_memories_wasm);
        defer vec.wasm_byte_vec_delete(&bytes);
        const mod = (if (backend == .aot) ext.wamr_module_new_precompiled(store, &bytes) else module.wasm_module_new(store, &bytes)) orelse
            return error.TestUnexpectedResult;
        defer refs.wasm_module_delete(mod);

        var param = [_]?*c_types.WasmValtype{types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32))};
        var params: c_types.WasmValtypeVec = .{};
        var results: c_types.WasmValtypeVec = .{};
        vec.wasm_valtype_vec_new(&params, 1, &param);
        const ft = types.wasm_functype_new(&params, &results) orelse return error.TestUnexpectedResult;
        defer types.wasm_functype_delete(ft);
        const grow_fn = func.wasm_func_new(store, ft, &HostGrow.grow) orelse return error.TestUnexpectedResult;
        defer refs.wasm_func_delete(grow_fn);
        var imports_arr = [_]?*c_types.WasmExtern{externs.wasm_func_as_extern(grow_fn)};
        var imports = c_types.WasmExternVec{ .size = 1, .data = &imports_arr };
        var trap: ?*c_types.WasmTrap = null;
        const inst = instance.wasm_instance_new(store, mod, &imports, &trap) orelse return error.TestUnexpectedResult;
        defer refs.wasm_instance_delete(inst);
        var exps: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst, &exps);
        defer vec.wasm_extern_vec_delete(&exps);
        const m0 = externs.wasm_extern_as_memory(exps.data.?[0]).?;
        const m1 = externs.wasm_extern_as_memory(exps.data.?[1]).?;
        const after_grow0 = externs.wasm_extern_as_func(exps.data.?[2]).?;
        const after_grow1 = externs.wasm_extern_as_func(exps.data.?[3]).?;
        const load0 = externs.wasm_extern_as_func(exps.data.?[4]).?;
        HostGrow.memory = m1;
        defer HostGrow.memory = null;

        externs.wasm_memory_data(m0).?[0] = 0x11;
        externs.wasm_memory_data(m1).?[0] = 0x22;
        // Growing memory 1, even by nothing, leaves memory 0 where it is.
        try testing.expectEqual(@as(?i32, 0x1122), callI32(after_grow0, &.{}));
        // The new page of memory 1, and both sizes.
        try testing.expectEqual(@as(?i32, 0x10233), callI32(after_grow1, &.{}));
        try testing.expectEqual(@as(?i32, null), callI32(load0, &.{65536}));
    }
}

test "wasm-c-api: an interpreted grow reaches compiled code that imports the memory twice" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm = try aot_compile.compileCoreWasm(testing.allocator, &imported_twice_wasm, .{});
    defer testing.allocator.free(cwasm);

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    // Interpreted unless the build has the JIT, which then grows it instead.
    var owner_bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&owner_bytes, owner_wasm.len, &owner_wasm);
    defer vec.wasm_byte_vec_delete(&owner_bytes);
    const owner_mod = module.wasm_module_new(store, &owner_bytes) orelse return error.TestUnexpectedResult;
    defer refs.wasm_module_delete(owner_mod);
    if (!config.jit) try testing.expectEqual(@backingInt(c_types.WamrBackend.interp), ext.wamr_module_backend(owner_mod));
    var empty = c_types.WasmExternVec{};
    var trap: ?*c_types.WasmTrap = null;
    const owner = instance.wasm_instance_new(store, owner_mod, &empty, &trap) orelse return error.TestUnexpectedResult;
    defer refs.wasm_instance_delete(owner);
    var owner_exps: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(owner, &owner_exps);
    defer vec.wasm_extern_vec_delete(&owner_exps);

    var aot_bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&aot_bytes, cwasm.len, cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&aot_bytes);
    const user_mod = ext.wamr_module_new_precompiled(store, &aot_bytes) orelse return error.TestUnexpectedResult;
    defer refs.wasm_module_delete(user_mod);
    var imports_arr = [_]?*c_types.WasmExtern{ owner_exps.data.?[1], owner_exps.data.?[0], owner_exps.data.?[0] };
    var imports = c_types.WasmExternVec{ .size = 3, .data = &imports_arr };
    const user = instance.wasm_instance_new(store, user_mod, &imports, &trap) orelse return error.TestUnexpectedResult;
    defer refs.wasm_instance_delete(user);
    var exps: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(user, &exps);
    defer vec.wasm_extern_vec_delete(&exps);

    // The new page through both indices, then the size through both.
    try testing.expectEqual(@as(?i32, 0x02024444), callI32(externs.wasm_extern_as_func(exps.data.?[0]).?, &.{}));
}
