//! Focused live-reference and cross-store wasm-c-api regressions.

const std = @import("std");
const builtin = @import("builtin");
const config = @import("../../config.zig");
const c_types = @import("c_types.zig");
const vec = @import("vec.zig");
const refs = @import("refs.zig");
const types = @import("types.zig");
const engine = @import("engine.zig");
const module = @import("module.zig");
const externs = @import("externs.zig");
const func = @import("func.zig");
const instance = @import("instance.zig");
const ext = @import("ext.zig");
const wasi = @import("wasi.zig");
const instantiation_state = @import("instantiation_state.zig");

const testing = std.testing;

test "wasm-c-api: concurrent externref interning and lookup is store-safe" {
    if (builtin.single_threaded) return error.SkipZigTest;

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store_ptr = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store_ptr);
    const store = engine.StoreObj.fromC(store_ptr).?;

    const thread_count = 8;
    const refs_per_thread = 64;
    const ref_count = thread_count * refs_per_thread;
    var foreign_refs: [ref_count]*c_types.WasmRef = undefined;
    defer for (foreign_refs) |ref| refs.refDelete(ref);
    for (&foreign_refs) |*slot| {
        slot.* = @ptrCast(refs.ForeignObj.create().?);
    }

    var handles: [ref_count]u32 = @splat(0);
    var start = std.atomic.Value(bool).init(false);
    const Worker = struct {
        store: *engine.StoreObj,
        refs: []*c_types.WasmRef,
        handles: []u32,
        start: *std.atomic.Value(bool),

        fn run(ctx: *@This()) void {
            while (!ctx.start.load(.acquire)) std.atomic.spinLoopHint();
            for (ctx.refs, ctx.handles) |ref, *handle| {
                handle.* = ctx.store.internExternRef(ref) catch 0 orelse 0;
            }
        }
    };

    var workers: [thread_count]Worker = undefined;
    var threads: [thread_count]std.Thread = undefined;
    for (&workers, &threads, 0..) |*worker, *thread, i| {
        const start_idx = i * refs_per_thread;
        const end_idx = start_idx + refs_per_thread;
        worker.* = .{
            .store = store,
            .refs = foreign_refs[start_idx..end_idx],
            .handles = handles[start_idx..end_idx],
            .start = &start,
        };
        thread.* = try std.Thread.spawn(.{}, Worker.run, .{worker});
    }
    start.store(true, .release);
    for (threads) |thread| thread.join();

    for (foreign_refs, handles) |expected, handle| {
        try testing.expect(handle != 0);
        const actual = store.lookupExternRefCopy(handle) orelse return error.TestUnexpectedResult;
        defer refs.refDelete(actual);
        try testing.expect(refs.refSame(expected, actual));
    }
}

test "wasm-c-api: concurrent AOT table imports retain every owner" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;
    if (builtin.single_threaded) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm = try aot_compile.compileCoreWasm(
        testing.allocator,
        &test_table_caller_wasm,
        .{},
    );
    defer testing.allocator.free(cwasm);

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    var bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&bytes, cwasm.len, cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&bytes);
    const mod = ext.wamr_module_new_precompiled(store, &bytes).?;
    defer refs.wasm_module_delete(mod);

    const limits = c_types.WasmLimits{ .min = 1, .max = 1 };
    const table_type = types.wasm_tabletype_new(
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)),
        &limits,
    ).?;
    const shared_table = externs.wasm_table_new(store, table_type, null).?;
    types.wasm_tabletype_delete(table_type);
    defer refs.wasm_table_delete(shared_table);

    var import_arr = [_]?*c_types.WasmExtern{externs.wasm_table_as_extern(shared_table)};
    var imports = c_types.WasmExternVec{ .size = 1, .data = &import_arr };
    var start = std.atomic.Value(bool).init(false);
    const Worker = struct {
        store: *c_types.WasmStore,
        module: *c_types.WasmModule,
        imports: *c_types.WasmExternVec,
        start: *std.atomic.Value(bool),
        instance: ?*c_types.WasmInstance = null,
        trap: ?*c_types.WasmTrap = null,

        fn run(ctx: *@This()) void {
            while (!ctx.start.load(.acquire)) std.atomic.spinLoopHint();
            ctx.instance = instance.wasm_instance_new(ctx.store, ctx.module, ctx.imports, &ctx.trap);
        }
    };

    var workers = [_]Worker{
        .{ .store = store, .module = mod, .imports = &imports, .start = &start },
        .{ .store = store, .module = mod, .imports = &imports, .start = &start },
    };
    const threads = [_]std.Thread{
        try std.Thread.spawn(.{}, Worker.run, .{&workers[0]}),
        try std.Thread.spawn(.{}, Worker.run, .{&workers[1]}),
    };
    start.store(true, .release);
    for (threads) |thread| thread.join();

    var success_count: usize = 0;
    for (&workers) |*worker| {
        if (worker.instance) |inst| {
            success_count += 1;
            refs.wasm_instance_delete(inst);
        }
        if (worker.trap) |trap| refs.wasm_trap_delete(trap);
    }
    try testing.expectEqual(@as(usize, workers.len), success_count);
    try testing.expectEqual(
        workers.len,
        engine.StoreObj.fromC(store).?.aotTableBindingInfo(
            externs.TableObj.fromC(shared_table).?.core_table,
        ).count,
    );
}

test "wasm-c-api: trapping AOT table.fill leaves a shared table usable" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const owner_cwasm = try aot_compile.compileCoreWasm(
        testing.allocator,
        @embedFile("table_fill_reuse"),
        .{},
    );
    defer testing.allocator.free(owner_cwasm);
    const importer_cwasm = try aot_compile.compileCoreWasm(
        testing.allocator,
        @embedFile("table_fill_reuse_importer"),
        .{},
    );
    defer testing.allocator.free(importer_cwasm);

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    var owner_bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&owner_bytes, owner_cwasm.len, owner_cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&owner_bytes);
    const owner_mod = ext.wamr_module_new_precompiled(store, &owner_bytes).?;
    defer refs.wasm_module_delete(owner_mod);
    var no_imports: c_types.WasmExternVec = .{};
    var trap: ?*c_types.WasmTrap = null;
    const owner = instance.wasm_instance_new(store, owner_mod, &no_imports, &trap).?;
    defer refs.wasm_instance_delete(owner);
    try testing.expect(trap == null);

    var owner_exports: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(owner, &owner_exports);
    defer vec.wasm_extern_vec_delete(&owner_exports);
    const table = externs.wasm_extern_as_table(owner_exports.data.?[0]).?;
    const owner_fn = externs.wasm_extern_as_func(owner_exports.data.?[1]).?;
    const fill_oob = externs.wasm_extern_as_func(owner_exports.data.?[2]).?;
    const fill_good = externs.wasm_extern_as_func(owner_exports.data.?[3]).?;
    const call = externs.wasm_extern_as_func(owner_exports.data.?[4]).?;

    var empty_args: c_types.WasmValVec = .{};
    var empty_results: c_types.WasmValVec = .{};
    const fill_trap = func.wasm_func_call(fill_oob, &empty_args, &empty_results).?;
    refs.wasm_trap_delete(fill_trap);
    try testing.expect(externs.wasm_table_set(table, 0, refs.wasm_func_as_ref(owner_fn)));
    try testing.expect(externs.wasm_table_grow(table, 1, refs.wasm_func_as_ref(owner_fn)));
    try testing.expect(func.wasm_func_call(fill_good, &empty_args, &empty_results) == null);

    var importer_bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&importer_bytes, importer_cwasm.len, importer_cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&importer_bytes);
    const importer_mod = ext.wamr_module_new_precompiled(store, &importer_bytes).?;
    defer refs.wasm_module_delete(importer_mod);
    var import_arr = [_]?*c_types.WasmExtern{externs.wasm_table_as_extern(table)};
    var imports = c_types.WasmExternVec{ .size = 1, .data = &import_arr };
    const importer = instance.wasm_instance_new(store, importer_mod, &imports, &trap) orelse {
        if (trap) |value| refs.wasm_trap_delete(value);
        return error.TestUnexpectedResult;
    };
    defer refs.wasm_instance_delete(importer);
    try testing.expect(trap == null);
    var importer_exports: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(importer, &importer_exports);
    defer vec.wasm_extern_vec_delete(&importer_exports);
    const set = externs.wasm_extern_as_func(importer_exports.data.?[0]).?;
    const grow = externs.wasm_extern_as_func(importer_exports.data.?[1]).?;
    const fill = externs.wasm_extern_as_func(importer_exports.data.?[2]).?;
    try testing.expect(func.wasm_func_call(set, &empty_args, &empty_results) == null);
    var grow_result = [_]c_types.WasmVal{.{}};
    var grow_results = c_types.WasmValVec{ .size = 1, .data = &grow_result };
    try testing.expect(func.wasm_func_call(grow, &empty_args, &grow_results) == null);
    try testing.expect(func.wasm_func_call(fill, &empty_args, &empty_results) == null);

    var call_arg = [_]c_types.WasmVal{.{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 0 } }};
    var call_result = [_]c_types.WasmVal{.{}};
    var call_args = c_types.WasmValVec{ .size = 1, .data = &call_arg };
    var call_results = c_types.WasmValVec{ .size = 1, .data = &call_result };
    try testing.expect(func.wasm_func_call(call, &call_args, &call_results) == null);
    try testing.expectEqual(@as(i32, 9), call_result[0].of.i32);
}

const test_aot_ref_regression_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x11, 0x04, 0x60,
    0x00, 0x01, 0x7f, 0x60, 0x01, 0x70, 0x01, 0x7f, 0x60, 0x00, 0x01, 0x70,
    0x60, 0x00, 0x00, 0x02, 0x0f, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x07, 0x6f,
    0x62, 0x73, 0x65, 0x72, 0x76, 0x65, 0x00, 0x01, 0x03, 0x07, 0x06, 0x00,
    0x02, 0x00, 0x02, 0x03, 0x03, 0x04, 0x04, 0x01, 0x70, 0x00, 0x01, 0x07,
    0x47, 0x06, 0x05, 0x74, 0x61, 0x62, 0x6c, 0x65, 0x01, 0x00, 0x09, 0x67,
    0x65, 0x74, 0x5f, 0x6c, 0x6f, 0x63, 0x61, 0x6c, 0x00, 0x02, 0x0a, 0x73,
    0x65, 0x6e, 0x64, 0x5f, 0x6c, 0x6f, 0x63, 0x61, 0x6c, 0x00, 0x03, 0x0b,
    0x72, 0x65, 0x74, 0x75, 0x72, 0x6e, 0x5f, 0x73, 0x6c, 0x6f, 0x74, 0x00,
    0x04, 0x08, 0x73, 0x65, 0x74, 0x5f, 0x6e, 0x75, 0x6c, 0x6c, 0x00, 0x05,
    0x09, 0x73, 0x65, 0x74, 0x5f, 0x6c, 0x6f, 0x63, 0x61, 0x6c, 0x00, 0x06,
    0x09, 0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x01, 0x0a, 0x2c, 0x06,
    0x05, 0x00, 0x41, 0xcd, 0x00, 0x0b, 0x04, 0x00, 0xd2, 0x01, 0x0b, 0x06,
    0x00, 0xd2, 0x01, 0x10, 0x00, 0x0b, 0x06, 0x00, 0x41, 0x00, 0x25, 0x00,
    0x0b, 0x08, 0x00, 0x41, 0x00, 0xd0, 0x70, 0x26, 0x00, 0x0b, 0x08, 0x00,
    0x41, 0x00, 0xd2, 0x01, 0x26, 0x00, 0x0b,
};

const test_aot_externref_global_mutation_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60,
    0x00, 0x00, 0x02, 0x0a, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x01, 0x67, 0x03,
    0x6f, 0x01, 0x03, 0x02, 0x01, 0x00, 0x07, 0x09, 0x01, 0x05, 0x63, 0x6c,
    0x65, 0x61, 0x72, 0x00, 0x00, 0x0a, 0x08, 0x01, 0x06, 0x00, 0xd0, 0x6f,
    0x24, 0x00, 0x0b,
};

const test_funcref_global_mutation_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x60,
    0x00, 0x01, 0x7f, 0x60, 0x00, 0x00, 0x03, 0x05, 0x04, 0x00, 0x00, 0x01,
    0x01, 0x06, 0x06, 0x01, 0x70, 0x01, 0xd2, 0x00, 0x0b, 0x07, 0x1d, 0x05,
    0x01, 0x67, 0x03, 0x00, 0x01, 0x61, 0x00, 0x00, 0x01, 0x62, 0x00, 0x01,
    0x05, 0x63, 0x6c, 0x65, 0x61, 0x72, 0x00, 0x02, 0x05, 0x73, 0x65, 0x74,
    0x5f, 0x62, 0x00, 0x03, 0x0a, 0x19, 0x04, 0x04, 0x00, 0x41, 0x0b, 0x0b,
    0x04, 0x00, 0x41, 0x16, 0x0b, 0x06, 0x00, 0xd0, 0x70, 0x24, 0x00, 0x0b,
    0x06, 0x00, 0xd2, 0x01, 0x24, 0x00, 0x0b,
};

const test_interp_table_mutator_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60,
    0x00, 0x00, 0x02, 0x0f, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x05, 0x74, 0x61,
    0x62, 0x6c, 0x65, 0x01, 0x70, 0x00, 0x01, 0x03, 0x02, 0x01, 0x00, 0x07,
    0x09, 0x01, 0x05, 0x63, 0x6c, 0x65, 0x61, 0x72, 0x00, 0x00, 0x0a, 0x0a,
    0x01, 0x08, 0x00, 0x41, 0x00, 0xd0, 0x70, 0x26, 0x00, 0x0b,
};

const test_typed_table_call_ref_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x03, 0x03, 0x02, 0x00, 0x00, 0x04, 0x06, 0x01,
    0x63, 0x00, 0x01, 0x01, 0x04, 0x07, 0x13, 0x03,
    0x03, 't',  'b',  'l',  0x01, 0x00, 0x03, 'i',
    'n',  'c',  0x00, 0x00, 0x03, 'r',  'u',  'n',
    0x00, 0x01, 0x09, 0x0c, 0x01, 0x06, 0x00, 0x41,
    0x00, 0x0b, 0x63, 0x00, 0x01, 0xd2, 0x00, 0x0b,
    0x0a, 0x14, 0x02, 0x07, 0x00, 0x20, 0x00, 0x41,
    0x01, 0x6a, 0x0b, 0x0a, 0x00, 0x20, 0x00, 0x41,
    0x00, 0x25, 0x00, 0x14, 0x00, 0x0b,
};

const test_typed_signature_global_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0b, 0x02, 0x60,
    0x00, 0x00, 0x60, 0x01, 0x63, 0x00, 0x01, 0x63, 0x00, 0x03, 0x02, 0x01,
    0x01, 0x06, 0x07, 0x01, 0x63, 0x00, 0x00, 0xd0, 0x00, 0x0b, 0x07, 0x0a,
    0x02, 0x02, 0x69, 0x64, 0x00, 0x00, 0x01, 0x67, 0x03, 0x00, 0x0a, 0x06,
    0x01, 0x04, 0x00, 0x20, 0x00, 0x0b, 0x00, 0x0b, 0x04, 0x6e, 0x61, 0x6d,
    0x65, 0x04, 0x04, 0x01, 0x00, 0x01, 0x74,
};

const test_table_exporter_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, 0x02,
    0x0e, 0x01, 0x03, 'e',  'n',  'v',  0x03, 't',
    'b',  'l',  0x01, 0x70, 0x01, 0x01, 0x04, 0x03,
    0x02, 0x01, 0x00, 0x07, 0x09, 0x01, 0x05, 'c',
    'a',  'l',  'l',  '0',  0x00, 0x00, 0x09, 0x07,
    0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x00, 0x0a,
    0x07, 0x01, 0x05, 0x00, 0x41, 0x89, 0x06, 0x0b,
};

const test_table_caller_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, 0x02,
    0x0e, 0x01, 0x03, 'e',  'n',  'v',  0x03, 't',
    'b',  'l',  0x01, 0x70, 0x01, 0x01, 0x04, 0x03,
    0x02, 0x01, 0x00, 0x07, 0x09, 0x01, 0x05, 'c',
    'a',  'l',  'l',  '0',  0x00, 0x00, 0x0a, 0x09,
    0x01, 0x07, 0x00, 0x41, 0x00, 0x11, 0x00, 0x00,
    0x0b,
};

const test_two_segment_oob_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, 0x02,
    0x0e, 0x01, 0x03, 'e',  'n',  'v',  0x03, 't',
    'b',  'l',  0x01, 0x70, 0x01, 0x01, 0x04, 0x03,
    0x02, 0x01, 0x00, 0x09, 0x0d, 0x02, 0x00, 0x41,
    0x00, 0x0b, 0x01, 0x00, 0x00, 0x41, 0x0a, 0x0b,
    0x01, 0x00, 0x0a, 0x07, 0x01, 0x05, 0x00, 0x41,
    0xde, 0x01, 0x0b,
};

const test_memory_rollback_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x02, 0x0d, 0x01, 0x03,
    0x65, 0x6e, 0x76, 0x03, 0x6d, 0x65, 0x6d, 0x02, 0x01, 0x01, 0x01, 0x0b,
    0x11, 0x02, 0x00, 0x41, 0x00, 0x0b, 0x03, 0x11, 0x22, 0x33, 0x00, 0x41,
    0x80, 0x80, 0x04, 0x0b, 0x01, 0x44,
};

const test_memory_table_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
    0x00, 0x01, 0x7f, 0x02, 0x1a, 0x02, 0x03, 0x65, 0x6e, 0x76, 0x03, 0x6d,
    0x65, 0x6d, 0x02, 0x01, 0x01, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x03, 0x74,
    0x62, 0x6c, 0x01, 0x70, 0x01, 0x02, 0x04, 0x03, 0x02, 0x01, 0x00, 0x09,
    0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x00, 0x0a, 0x07, 0x01, 0x05,
    0x00, 0x41, 0x89, 0x06, 0x0b, 0x0b, 0x09, 0x01, 0x00, 0x41, 0x00, 0x0b,
    0x03, 0x11, 0x22, 0x33,
};

const test_aot_table_grow_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
    0x00, 0x01, 0x7f, 0x03, 0x04, 0x03, 0x00, 0x00, 0x00, 0x04, 0x05, 0x01,
    0x70, 0x01, 0x01, 0x04, 0x07, 0x15, 0x03, 0x03, 0x74, 0x62, 0x6c, 0x01,
    0x00, 0x04, 0x67, 0x72, 0x6f, 0x77, 0x00, 0x01, 0x04, 0x63, 0x61, 0x6c,
    0x6c, 0x00, 0x02, 0x09, 0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x00,
    0x0a, 0x19, 0x03, 0x05, 0x00, 0x41, 0xcd, 0x00, 0x0b, 0x09, 0x00, 0xd2,
    0x00, 0x41, 0x01, 0xfc, 0x0f, 0x00, 0x0b, 0x07, 0x00, 0x41, 0x01, 0x11,
    0x00, 0x00, 0x0b,
};

const test_aot_cross_table_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x60,
    0x00, 0x01, 0x7f, 0x60, 0x00, 0x00, 0x02, 0x1b, 0x02, 0x03, 0x65, 0x6e,
    0x76, 0x03, 0x73, 0x72, 0x63, 0x01, 0x70, 0x01, 0x01, 0x04, 0x03, 0x65,
    0x6e, 0x76, 0x03, 0x64, 0x73, 0x74, 0x01, 0x70, 0x01, 0x01, 0x04, 0x03,
    0x04, 0x03, 0x01, 0x00, 0x00, 0x07, 0x15, 0x03, 0x03, 0x73, 0x65, 0x74,
    0x00, 0x00, 0x04, 0x67, 0x72, 0x6f, 0x77, 0x00, 0x01, 0x04, 0x63, 0x61,
    0x6c, 0x6c, 0x00, 0x02, 0x0a, 0x20, 0x03, 0x0a, 0x00, 0x41, 0x00, 0x41,
    0x00, 0x25, 0x00, 0x26, 0x01, 0x0b, 0x0b, 0x00, 0x41, 0x00, 0x25, 0x00,
    0x41, 0x01, 0xfc, 0x0f, 0x01, 0x0b, 0x07, 0x00, 0x41, 0x01, 0x11, 0x00,
    0x01, 0x0b,
};

const test_aot_live_imported_global_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
    0x00, 0x01, 0x7f, 0x02, 0x18, 0x02, 0x03, 0x65, 0x6e, 0x76, 0x01, 0x67,
    0x03, 0x7f, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x07, 0x6f, 0x62, 0x73, 0x65,
    0x72, 0x76, 0x65, 0x00, 0x00, 0x03, 0x02, 0x01, 0x00, 0x07, 0x07, 0x01,
    0x03, 0x72, 0x75, 0x6e, 0x00, 0x01, 0x0a, 0x0b, 0x01, 0x09, 0x00, 0x41,
    0xfb, 0x00, 0x24, 0x00, 0x10, 0x00, 0x0b, 0x00, 0x17, 0x04, 0x6e, 0x61,
    0x6d, 0x65, 0x01, 0x0a, 0x01, 0x00, 0x07, 0x6f, 0x62, 0x73, 0x65, 0x72,
    0x76, 0x65, 0x07, 0x04, 0x01, 0x00, 0x01, 0x67,
};

const test_aot_imported_table_segment_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
    0x00, 0x01, 0x7f, 0x02, 0x0e, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x03, 0x74,
    0x62, 0x6c, 0x01, 0x70, 0x01, 0x01, 0x04, 0x03, 0x03, 0x02, 0x00, 0x00,
    0x07, 0x09, 0x01, 0x05, 0x63, 0x61, 0x6c, 0x6c, 0x30, 0x00, 0x01, 0x09,
    0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x00, 0x0a, 0x0f, 0x02, 0x05,
    0x00, 0x41, 0x89, 0x06, 0x0b, 0x07, 0x00, 0x41, 0x00, 0x11, 0x00, 0x00,
    0x0b, 0x00, 0x11, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x04, 0x01, 0x00,
    0x01, 0x66, 0x04, 0x04, 0x01, 0x00, 0x01, 0x74,
};

const test_aot_nested_global_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0a, 0x02, 0x60,
    0x00, 0x01, 0x7f, 0x60, 0x01, 0x7f, 0x01, 0x7f, 0x02, 0x19, 0x02, 0x03,
    0x65, 0x6e, 0x76, 0x01, 0x67, 0x03, 0x7f, 0x01, 0x03, 0x65, 0x6e, 0x76,
    0x08, 0x63, 0x61, 0x6c, 0x6c, 0x62, 0x61, 0x63, 0x6b, 0x00, 0x00, 0x03,
    0x02, 0x01, 0x01, 0x07, 0x07, 0x01, 0x03, 0x72, 0x75, 0x6e, 0x00, 0x01,
    0x0a, 0x0a, 0x01, 0x08, 0x00, 0x20, 0x00, 0x24, 0x00, 0x10, 0x00, 0x0b,
    0x00, 0x18, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x0b, 0x01, 0x00, 0x08,
    0x63, 0x61, 0x6c, 0x6c, 0x62, 0x61, 0x63, 0x6b, 0x07, 0x04, 0x01, 0x00,
    0x01, 0x67,
};

test "wasm-c-api: typed funcref table and call_ref use interpreter fallback" {
    if (comptime !config.interp) return error.SkipZigTest;

    var bin: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&bin, test_typed_table_call_ref_wasm.len, &test_typed_table_call_ref_wasm);
    defer vec.wasm_byte_vec_delete(&bin);

    {
        const eng = engine.wasm_engine_new().?;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng).?;
        defer engine.wasm_store_delete(store);
        const mod = module.wasm_module_new(store, &bin) orelse return error.TestUnexpectedResult;
        defer refs.wasm_module_delete(mod);
        try testing.expectEqual(@backingInt(c_types.WamrBackend.interp), ext.wamr_module_backend(mod));

        var empty = c_types.WasmExternVec{};
        var trap: ?*c_types.WasmTrap = null;
        const inst = instance.wasm_instance_new(store, mod, &empty, &trap) orelse return error.TestUnexpectedResult;
        defer refs.wasm_instance_delete(inst);
        var exports: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst, &exports);
        defer vec.wasm_extern_vec_delete(&exports);

        var args_arr = [_]c_types.WasmVal{.{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 41 } }};
        var results_arr = [_]c_types.WasmVal{.{}};
        var args = c_types.WasmValVec{ .size = 1, .data = &args_arr };
        var results = c_types.WasmValVec{ .size = 1, .data = &results_arr };
        try testing.expect(func.wasm_func_call(externs.wasm_extern_as_func(exports.data.?[2]).?, &args, &results) == null);
        try testing.expectEqual(@as(i32, 42), results_arr[0].of.i32);
    }

    if (comptime config.jit) {
        const cfg = engine.wasm_config_new().?;
        ext.wamr_config_set_backend(cfg, @backingInt(c_types.WamrBackend.jit));
        const eng = engine.wasm_engine_new_with_config(cfg).?;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng).?;
        defer engine.wasm_store_delete(store);
        try testing.expect(module.wasm_module_new(store, &bin) == null);
    }
}

test "wasm-c-api: typed function and global references use interpreter fallback" {
    if (comptime !config.interp) return error.SkipZigTest;

    var bin: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&bin, test_typed_signature_global_wasm.len, &test_typed_signature_global_wasm);
    defer vec.wasm_byte_vec_delete(&bin);

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);
    const mod = module.wasm_module_new(store, &bin).?;
    defer refs.wasm_module_delete(mod);
    try testing.expectEqual(@backingInt(c_types.WamrBackend.interp), ext.wamr_module_backend(mod));

    if (comptime config.jit) {
        const cfg = engine.wasm_config_new().?;
        ext.wamr_config_set_backend(cfg, @backingInt(c_types.WamrBackend.jit));
        const jit_eng = engine.wasm_engine_new_with_config(cfg).?;
        defer engine.wasm_engine_delete(jit_eng);
        const jit_store = engine.wasm_store_new(jit_eng).?;
        defer engine.wasm_store_delete(jit_store);
        try testing.expect(module.wasm_module_new(jit_store, &bin) == null);
    }
}

test "wasm-c-api: interpreter element initialization rollback restores imported table" {
    if (comptime !config.interp) return error.SkipZigTest;

    const cfg = engine.wasm_config_new().?;
    ext.wamr_config_set_backend(cfg, @backingInt(c_types.WamrBackend.interp));
    const eng = engine.wasm_engine_new_with_config(cfg).?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    const limits = c_types.WasmLimits{ .min = 2, .max = 4 };
    const table_type = types.wasm_tabletype_new(
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)),
        &limits,
    ).?;
    const shared_table = externs.wasm_table_new(store, table_type, null).?;
    types.wasm_tabletype_delete(table_type);
    defer refs.wasm_table_delete(shared_table);

    const modules = [_][]const u8{
        &test_table_exporter_wasm,
        &test_table_caller_wasm,
        &test_two_segment_oob_wasm,
    };
    var loaded: [modules.len]*c_types.WasmModule = undefined;
    for (modules, 0..) |bytes, i| {
        var byte_vec: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&byte_vec, bytes.len, bytes.ptr);
        defer vec.wasm_byte_vec_delete(&byte_vec);
        loaded[i] = module.wasm_module_new(store, &byte_vec).?;
    }
    defer for (loaded) |mod| refs.wasm_module_delete(mod);

    var import_arr = [_]?*c_types.WasmExtern{externs.wasm_table_as_extern(shared_table)};
    var imports = c_types.WasmExternVec{ .size = 1, .data = &import_arr };
    var trap: ?*c_types.WasmTrap = null;
    const exporter = instance.wasm_instance_new(store, loaded[0], &imports, &trap).?;
    defer refs.wasm_instance_delete(exporter);
    const caller = instance.wasm_instance_new(store, loaded[1], &imports, &trap).?;
    defer refs.wasm_instance_delete(caller);

    try testing.expect(instance.wasm_instance_new(store, loaded[2], &imports, &trap) == null);
    try testing.expect(trap != null);
    refs.wasm_trap_delete(trap);

    var exports: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(caller, &exports);
    defer vec.wasm_extern_vec_delete(&exports);
    var empty_args: c_types.WasmValVec = .{};
    var result_arr = [_]c_types.WasmVal{.{}};
    var results = c_types.WasmValVec{ .size = 1, .data = &result_arr };
    try testing.expect(func.wasm_func_call(
        externs.wasm_extern_as_func(exports.data.?[0]).?,
        &empty_args,
        &results,
    ) == null);
    try testing.expectEqual(@as(i32, 777), result_arr[0].of.i32);
}

test "wasm-c-api: table rollback preserves intervening host and guest mutations" {
    if (comptime !config.interp) return error.SkipZigTest;

    const cfg = engine.wasm_config_new().?;
    ext.wamr_config_set_backend(cfg, @backingInt(c_types.WamrBackend.interp));
    const eng = engine.wasm_engine_new_with_config(cfg).?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    const limits = c_types.WasmLimits{ .min = 2, .max = 4 };
    const table_type = types.wasm_tabletype_new(
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)),
        &limits,
    ).?;
    const table = externs.wasm_table_new(store, table_type, null).?;
    types.wasm_tabletype_delete(table_type);
    defer refs.wasm_table_delete(table);
    const core = externs.TableObj.fromC(table).?.core_table;

    var bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&bytes, test_interp_table_mutator_wasm.len, &test_interp_table_mutator_wasm);
    defer vec.wasm_byte_vec_delete(&bytes);
    const mod = module.wasm_module_new(store, &bytes).?;
    defer refs.wasm_module_delete(mod);
    var import_arr = [_]?*c_types.WasmExtern{externs.wasm_table_as_extern(table)};
    var imports = c_types.WasmExternVec{ .size = 1, .data = &import_arr };
    var trap: ?*c_types.WasmTrap = null;
    const inst = instance.wasm_instance_new(store, mod, &imports, &trap).?;
    defer refs.wasm_instance_delete(inst);
    var exports: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst, &exports);
    defer vec.wasm_extern_vec_delete(&exports);

    const callback = struct {
        fn run(_: ?*const c_types.WasmValVec, _: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            return null;
        }
    }.run;
    var params: c_types.WasmValtypeVec = .{};
    var results: c_types.WasmValtypeVec = .{};
    const ft = types.wasm_functype_new(&params, &results).?;
    defer types.wasm_functype_delete(ft);
    const host = func.wasm_func_new(store, ft, &callback).?;
    defer refs.wasm_func_delete(host);

    var snapshots = instantiation_state.TableSnapshots{};
    defer snapshots.deinit();
    try snapshots.add(core);
    try testing.expect(snapshots.begin());
    defer snapshots.end();
    {
        core.lock();
        defer core.unlock();
        try core.writeInitialization(0, .{ .value = .{ .funcref = 99 } });
    }
    try testing.expect(externs.wasm_table_set(table, 0, refs.wasm_func_as_ref(host)));
    {
        core.lock();
        defer core.unlock();
        try core.writeInitialization(0, .{ .value = .{ .funcref = 100 } });
        try core.writeInitialization(0, .{ .value = .{ .funcref = 101 } });
    }
    snapshots.restore();
    const retained = externs.wasm_table_get(table, 0).?;
    defer refs.wasm_ref_delete(retained);
    try testing.expect(refs.wasm_ref_same(retained, refs.wasm_func_as_ref(host)));
    snapshots.end();

    var guest_snapshots = instantiation_state.TableSnapshots{};
    defer guest_snapshots.deinit();
    try guest_snapshots.add(core);
    try testing.expect(guest_snapshots.begin());
    defer guest_snapshots.end();
    {
        core.lock();
        defer core.unlock();
        try core.writeInitialization(0, .{ .value = .{ .funcref = 99 } });
    }
    var empty: c_types.WasmValVec = .{};
    try testing.expect(func.wasm_func_call(
        externs.wasm_extern_as_func(exports.data.?[0]).?,
        &empty,
        &empty,
    ) == null);
    guest_snapshots.restore();
    try testing.expect(externs.wasm_table_get(table, 0) == null);
    guest_snapshots.end();

    var unrelated_snapshots = instantiation_state.TableSnapshots{};
    defer unrelated_snapshots.deinit();
    try unrelated_snapshots.add(core);
    try testing.expect(unrelated_snapshots.begin());
    defer unrelated_snapshots.end();
    {
        core.lock();
        defer core.unlock();
        try core.writeInitialization(0, .{ .value = .{ .funcref = 99 } });
    }
    try testing.expect(externs.wasm_table_set(table, 1, refs.wasm_func_as_ref(host)));
    unrelated_snapshots.restore();
    try testing.expect(externs.wasm_table_get(table, 0) == null);
    const unrelated = externs.wasm_table_get(table, 1).?;
    defer refs.wasm_ref_delete(unrelated);
    try testing.expect(refs.wasm_ref_same(unrelated, refs.wasm_func_as_ref(host)));
}

test "wasm-c-api: data segment failures leave imported memory unchanged" {
    const limits = c_types.WasmLimits{ .min = 1, .max = 1 };
    const initial = [_]u8{ 0xa1, 0xa2, 0xa3 };
    if (comptime config.interp) {
        const cfg = engine.wasm_config_new().?;
        ext.wamr_config_set_backend(cfg, @backingInt(c_types.WamrBackend.interp));
        const eng = engine.wasm_engine_new_with_config(cfg).?;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng).?;
        defer engine.wasm_store_delete(store);
        const mt = types.wasm_memorytype_new(&limits).?;
        const memory = externs.wasm_memory_new(store, mt).?;
        types.wasm_memorytype_delete(mt);
        defer refs.wasm_memory_delete(memory);
        @memcpy(externs.wasm_memory_data(memory).?[0..3], &initial);
        var bytes: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&bytes, test_memory_rollback_wasm.len, &test_memory_rollback_wasm);
        defer vec.wasm_byte_vec_delete(&bytes);
        const mod = module.wasm_module_new(store, &bytes).?;
        defer refs.wasm_module_delete(mod);
        var import_arr = [_]?*c_types.WasmExtern{externs.wasm_memory_as_extern(memory)};
        var imports = c_types.WasmExternVec{ .size = 1, .data = &import_arr };
        var trap: ?*c_types.WasmTrap = null;
        try testing.expect(instance.wasm_instance_new(store, mod, &imports, &trap) == null);
        try testing.expect(trap != null);
        refs.wasm_trap_delete(trap);
        try testing.expectEqualSlices(u8, &initial, externs.wasm_memory_data(memory).?[0..3]);
    }
    if (comptime config.aot) {
        if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;
        const aot_compile = @import("../../component/aot_compile.zig");
        const cwasm = try aot_compile.compileCoreWasm(testing.allocator, &test_memory_rollback_wasm, .{});
        defer testing.allocator.free(cwasm);
        const eng = engine.wasm_engine_new().?;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng).?;
        defer engine.wasm_store_delete(store);
        const mt = types.wasm_memorytype_new(&limits).?;
        const memory = externs.wasm_memory_new(store, mt).?;
        types.wasm_memorytype_delete(mt);
        defer refs.wasm_memory_delete(memory);
        @memcpy(externs.wasm_memory_data(memory).?[0..3], &initial);
        var bytes: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&bytes, cwasm.len, cwasm.ptr);
        defer vec.wasm_byte_vec_delete(&bytes);
        const mod = ext.wamr_module_new_precompiled(store, &bytes).?;
        defer refs.wasm_module_delete(mod);
        var import_arr = [_]?*c_types.WasmExtern{externs.wasm_memory_as_extern(memory)};
        var imports = c_types.WasmExternVec{ .size = 1, .data = &import_arr };
        var trap: ?*c_types.WasmTrap = null;
        try testing.expect(instance.wasm_instance_new(store, mod, &imports, &trap) == null);
        try testing.expect(trap != null);
        refs.wasm_trap_delete(trap);
        try testing.expectEqualSlices(u8, &initial, externs.wasm_memory_data(memory).?[0..3]);
    }
}

test "wasm-c-api: AOT rejects all out-of-bounds active element segments" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;
    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm = try aot_compile.compileCoreWasm(testing.allocator, &test_two_segment_oob_wasm, .{});
    defer testing.allocator.free(cwasm);
    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);
    const limits = c_types.WasmLimits{ .min = 2, .max = 4 };
    const tt = types.wasm_tabletype_new(types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)), &limits).?;
    const table = externs.wasm_table_new(store, tt, null).?;
    types.wasm_tabletype_delete(tt);
    defer refs.wasm_table_delete(table);
    var bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&bytes, cwasm.len, cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&bytes);
    const mod = ext.wamr_module_new_precompiled(store, &bytes).?;
    defer refs.wasm_module_delete(mod);
    var import_arr = [_]?*c_types.WasmExtern{externs.wasm_table_as_extern(table)};
    var imports = c_types.WasmExternVec{ .size = 1, .data = &import_arr };
    var trap: ?*c_types.WasmTrap = null;
    try testing.expect(instance.wasm_instance_new(store, mod, &imports, &trap) == null);
    try testing.expect(trap != null);
    var message: c_types.WasmMessage = .{};
    refs.wasm_trap_message(trap, &message);
    defer vec.wasm_byte_vec_delete(&message);
    try testing.expect(std.mem.indexOf(u8, message.data.?[0..message.size], "ElemSegmentOutOfBounds") != null);
    refs.wasm_trap_delete(trap);
    try testing.expect(externs.wasm_table_get(table, 0) == null);
    try testing.expect(externs.wasm_table_get(table, 1) == null);

    const malformed = try testing.allocator.dupe(u8, cwasm);
    defer testing.allocator.free(malformed);
    var pos: usize = 8;
    while (pos + 8 <= malformed.len) {
        const kind = std.mem.readInt(u32, malformed[pos..][0..4], .little);
        const size = std.mem.readInt(u32, malformed[pos + 4 ..][0..4], .little);
        if (kind == 11) {
            const index = pos + 8 + 4 + 1 + 4 + 8 + 4;
            std.mem.writeInt(u32, malformed[index..][0..4], 0x7fff_ffff, .little);
            break;
        }
        pos += 8 + size;
    } else return error.TestUnexpectedResult;
    var malformed_bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&malformed_bytes, malformed.len, malformed.ptr);
    defer vec.wasm_byte_vec_delete(&malformed_bytes);
    const malformed_mod = ext.wamr_module_new_precompiled(store, &malformed_bytes).?;
    defer refs.wasm_module_delete(malformed_mod);
    try testing.expect(instance.wasm_instance_new(store, malformed_mod, &imports, &trap) == null);
    try testing.expect(trap != null);
    var invalid_message: c_types.WasmMessage = .{};
    refs.wasm_trap_message(trap, &invalid_message);
    defer vec.wasm_byte_vec_delete(&invalid_message);
    try testing.expect(std.mem.indexOf(u8, invalid_message.data.?[0..invalid_message.size], "InvalidElementFunction") != null);
    refs.wasm_trap_delete(trap);
    try testing.expect(externs.wasm_table_get(table, 0) == null);
}

test "wasm-c-api: AOT guest table grow preserves non-null funcref metadata" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;
    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm = try aot_compile.compileCoreWasm(testing.allocator, &test_aot_table_grow_wasm, .{});
    defer testing.allocator.free(cwasm);
    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);
    var bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&bytes, cwasm.len, cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&bytes);
    const mod = ext.wamr_module_new_precompiled(store, &bytes).?;
    defer refs.wasm_module_delete(mod);
    var imports: c_types.WasmExternVec = .{};
    var trap: ?*c_types.WasmTrap = null;
    const inst = instance.wasm_instance_new(store, mod, &imports, &trap).?;
    defer refs.wasm_instance_delete(inst);
    var exports: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst, &exports);
    defer vec.wasm_extern_vec_delete(&exports);
    const table = externs.wasm_extern_as_table(exports.data.?[0]).?;
    const grow = externs.wasm_extern_as_func(exports.data.?[1]).?;
    const call = externs.wasm_extern_as_func(exports.data.?[2]).?;
    var empty: c_types.WasmValVec = .{};
    var result = [_]c_types.WasmVal{.{}};
    var results = c_types.WasmValVec{ .size = 1, .data = &result };
    try testing.expect(func.wasm_func_call(grow, &empty, &results) == null);
    try testing.expectEqual(@as(i32, 1), result[0].of.i32);
    const ref = externs.wasm_table_get(table, 1).?;
    defer refs.wasm_ref_delete(ref);
    try testing.expect(func.wasm_func_call(refs.wasm_ref_as_func(ref).?, &empty, &results) == null);
    try testing.expectEqual(@as(i32, 77), result[0].of.i32);
    try testing.expect(func.wasm_func_call(call, &empty, &results) == null);
    try testing.expectEqual(@as(i32, 77), result[0].of.i32);
}

test "wasm-c-api: AOT cross-table host funcrefs survive set and grow" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;
    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm = try aot_compile.compileCoreWasm(testing.allocator, &test_aot_cross_table_wasm, .{});
    defer testing.allocator.free(cwasm);
    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);
    const limits = c_types.WasmLimits{ .min = 1, .max = 4 };
    const tt = types.wasm_tabletype_new(types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)), &limits).?;
    const source = externs.wasm_table_new(store, tt, null).?;
    const destination = externs.wasm_table_new(store, tt, null).?;
    types.wasm_tabletype_delete(tt);
    defer refs.wasm_table_delete(source);
    defer refs.wasm_table_delete(destination);
    var params: c_types.WasmValtypeVec = .{};
    var result_types = [_]?*c_types.WasmValtype{types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32))};
    var results_type: c_types.WasmValtypeVec = .{};
    vec.wasm_valtype_vec_new(&results_type, 1, &result_types);
    const ft = types.wasm_functype_new(&params, &results_type).?;
    defer types.wasm_functype_delete(ft);
    const callback = struct {
        fn run(_: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            results.?.data.?[0] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 77 } };
            return null;
        }
    }.run;
    const host = func.wasm_func_new(store, ft, &callback).?;
    defer refs.wasm_func_delete(host);
    try testing.expect(externs.wasm_table_set(source, 0, refs.wasm_func_as_ref(host)));
    var bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&bytes, cwasm.len, cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&bytes);
    const mod = ext.wamr_module_new_precompiled(store, &bytes).?;
    defer refs.wasm_module_delete(mod);
    var import_arr = [_]?*c_types.WasmExtern{
        externs.wasm_table_as_extern(source),
        externs.wasm_table_as_extern(destination),
    };
    var imports = c_types.WasmExternVec{ .size = import_arr.len, .data = &import_arr };
    var trap: ?*c_types.WasmTrap = null;
    const inst = instance.wasm_instance_new(store, mod, &imports, &trap).?;
    defer refs.wasm_instance_delete(inst);
    var exports: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst, &exports);
    defer vec.wasm_extern_vec_delete(&exports);
    const set = externs.wasm_extern_as_func(exports.data.?[0]).?;
    const grow = externs.wasm_extern_as_func(exports.data.?[1]).?;
    const call = externs.wasm_extern_as_func(exports.data.?[2]).?;
    var empty: c_types.WasmValVec = .{};
    var result = [_]c_types.WasmVal{.{}};
    var results = c_types.WasmValVec{ .size = 1, .data = &result };
    try testing.expect(func.wasm_func_call(set, &empty, &empty) == null);
    const set_ref = externs.wasm_table_get(destination, 0).?;
    defer refs.wasm_ref_delete(set_ref);
    try testing.expect(refs.wasm_ref_same(set_ref, refs.wasm_func_as_ref(host)));
    try testing.expect(func.wasm_func_call(grow, &empty, &results) == null);
    try testing.expectEqual(@as(i32, 1), result[0].of.i32);
    const grown = externs.wasm_table_get(destination, 1).?;
    defer refs.wasm_ref_delete(grown);
    try testing.expect(refs.wasm_ref_same(grown, refs.wasm_func_as_ref(host)));
    try testing.expect(func.wasm_func_call(call, &empty, &results) == null);
    try testing.expectEqual(@as(i32, 77), result[0].of.i32);

    // The same host function can also have a module index. Store ref.func 0
    // in an imported global and an exported table, then recover both in C.
    const imported = [_]u8{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x60,
        0x00, 0x01, 0x7f, 0x60, 0x00, 0x00, 0x02, 0x15, 0x02, 0x03, 0x65, 0x6e,
        0x76, 0x04, 0x68, 0x6f, 0x73, 0x74, 0x00, 0x00, 0x03, 0x65, 0x6e, 0x76,
        0x01, 0x67, 0x03, 0x70, 0x01, 0x03, 0x02, 0x01, 0x01, 0x04, 0x04, 0x01,
        0x70, 0x00, 0x01, 0x07, 0x0b, 0x02, 0x01, 0x74, 0x01, 0x00, 0x03, 0x73,
        0x65, 0x74, 0x00, 0x01, 0x09, 0x05, 0x01, 0x03, 0x00, 0x01, 0x00, 0x0a,
        0x0e, 0x01, 0x0c, 0x00, 0xd2, 0x00, 0x24, 0x00, 0x41, 0x00, 0xd2, 0x00,
        0x26, 0x00, 0x0b,
    };
    const compiled = try aot_compile.compileCoreWasm(testing.allocator, &imported, .{});
    defer testing.allocator.free(compiled);
    var code = c_types.WasmByteVec{ .size = compiled.len, .data = compiled.ptr };
    const mod2 = ext.wamr_module_new_precompiled(store, &code).?;
    defer refs.wasm_module_delete(mod2);
    const kind = @backingInt(c_types.WasmValKind.funcref);
    const gt = types.wasm_globaltype_new(types.wasm_valtype_new(kind), @backingInt(c_types.WasmMutability.@"var")).?;
    defer types.wasm_globaltype_delete(gt);
    const global = externs.wasm_global_new(store, gt, &.{ .kind = kind, .of = .{ .ref = null } }).?;
    defer refs.wasm_global_delete(global);
    var args = [_]?*c_types.WasmExtern{ externs.wasm_func_as_extern(host), externs.wasm_global_as_extern(global) };
    const inst2 = instance.wasm_instance_new(store, mod2, &.{ .size = args.len, .data = &args }, &trap).?;
    defer refs.wasm_instance_delete(inst2);
    var exports2: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst2, &exports2);
    defer vec.wasm_extern_vec_delete(&exports2);
    try testing.expect(func.wasm_func_call(externs.wasm_extern_as_func(exports2.data.?[1]).?, &empty, &empty) == null);
    const slot = externs.wasm_table_get(externs.wasm_extern_as_table(exports2.data.?[0]), 0).?;
    defer refs.wasm_ref_delete(slot);
    try testing.expect(refs.wasm_ref_same(slot, refs.wasm_func_as_ref(host)));
    var value: c_types.WasmVal = .{};
    externs.wasm_global_get(global, &value);
    defer refs.wasm_val_delete(&value);
    try testing.expect(refs.wasm_ref_same(value.of.ref, refs.wasm_func_as_ref(host)));
}

test "wasm-c-api: explicit AOT WASI imports retain identity and callable instance context" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;
    // Re-export sched_yield both directly and via an active table element.
    const wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
        0x00, 0x01, 0x7f, 0x02, 0x26, 0x01, 0x16, 0x77, 0x61, 0x73, 0x69, 0x5f,
        0x73, 0x6e, 0x61, 0x70, 0x73, 0x68, 0x6f, 0x74, 0x5f, 0x70, 0x72, 0x65,
        0x76, 0x69, 0x65, 0x77, 0x31, 0x0b, 0x73, 0x63, 0x68, 0x65, 0x64, 0x5f,
        0x79, 0x69, 0x65, 0x6c, 0x64, 0x00, 0x00, 0x04, 0x04, 0x01, 0x70, 0x00,
        0x01, 0x07, 0x09, 0x02, 0x01, 0x74, 0x01, 0x00, 0x01, 0x79, 0x00, 0x00,
        0x09, 0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x00,
    };
    const aot_compile = @import("../../component/aot_compile.zig");
    const compiled = try aot_compile.compileCoreWasm(testing.allocator, &wasm, .{});
    defer testing.allocator.free(compiled);
    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);
    const mod = ext.wamr_module_new_precompiled(store, &.{ .size = compiled.len, .data = compiled.ptr }).?;
    defer refs.wasm_module_delete(mod);
    var import_types: c_types.WasmImporttypeVec = .{};
    module.wasm_module_imports(mod, &import_types);
    defer vec.wasm_importtype_vec_delete(&import_types);
    const wi = wasi.wasi_instance_new(store, null, wasi.wasi_config_new(), null).?;
    defer wasi.wasi_instance_delete(wi);
    const supplied = wasi.wasi_instance_bind_import(wi, import_types.data.?[0]).?;
    defer refs.wasm_extern_delete(supplied);
    var args = [_]?*c_types.WasmExtern{supplied};
    const inst = instance.wasm_instance_new(store, mod, &.{ .size = args.len, .data = &args }, null).?;
    defer refs.wasm_instance_delete(inst);
    var exports: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst, &exports);
    defer vec.wasm_extern_vec_delete(&exports);
    const slot = externs.wasm_table_get(externs.wasm_extern_as_table(exports.data.?[0]), 0).?;
    defer refs.wasm_ref_delete(slot);
    var empty: c_types.WasmValVec = .{};
    var result = [_]c_types.WasmVal{.{}};
    var results = c_types.WasmValVec{ .size = 1, .data = &result };
    try testing.expect(func.wasm_func_call(refs.wasm_ref_as_func(slot), &empty, &results) == null);
    try testing.expectEqual(@as(i32, 0), result[0].of.i32);
    try testing.expect(refs.wasm_ref_same(slot, refs.wasm_func_as_ref(externs.wasm_extern_as_func(supplied))));
    try testing.expect(refs.wasm_extern_same(supplied, exports.data.?[1]));
}

test "wasm-c-api: imported AOT global reads live state during host callback" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm = try aot_compile.compileCoreWasm(
        testing.allocator,
        &test_aot_live_imported_global_wasm,
        .{},
    );
    defer testing.allocator.free(cwasm);

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    const global_type = types.wasm_globaltype_new(
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32)),
        @backingInt(c_types.WasmMutability.@"var"),
    ).?;
    const initial = c_types.WasmVal{
        .kind = @backingInt(c_types.WasmValKind.i32),
        .of = .{ .i32 = 0 },
    };
    const global = externs.wasm_global_new(store, global_type, &initial).?;
    types.wasm_globaltype_delete(global_type);
    defer refs.wasm_global_delete(global);

    const Observer = struct {
        fn callback(
            env: ?*anyopaque,
            _: ?*const c_types.WasmValVec,
            results: ?*c_types.WasmValVec,
        ) callconv(.c) ?*c_types.WasmTrap {
            const imported_global: *c_types.WasmGlobal = @ptrCast(@alignCast(env.?));
            var value: c_types.WasmVal = .{};
            externs.wasm_global_get(imported_global, &value);
            results.?.data.?[0] = value;
            return null;
        }
    };
    var observer_params: c_types.WasmValtypeVec = .{};
    var observer_results_arr = [_]?*c_types.WasmValtype{
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32)),
    };
    var observer_results: c_types.WasmValtypeVec = .{};
    vec.wasm_valtype_vec_new(&observer_results, 1, &observer_results_arr);
    const observer_type = types.wasm_functype_new(&observer_params, &observer_results).?;
    defer types.wasm_functype_delete(observer_type);
    const observer = func.wasm_func_new_with_env(
        store,
        observer_type,
        &Observer.callback,
        global,
        null,
    ).?;
    defer refs.wasm_func_delete(observer);

    var bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&bytes, cwasm.len, cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&bytes);
    const mod = ext.wamr_module_new_precompiled(store, &bytes).?;
    defer refs.wasm_module_delete(mod);
    var import_arr = [_]?*c_types.WasmExtern{
        externs.wasm_global_as_extern(global),
        externs.wasm_func_as_extern(observer),
    };
    var imports = c_types.WasmExternVec{ .size = import_arr.len, .data = &import_arr };
    var trap: ?*c_types.WasmTrap = null;
    const inst = instance.wasm_instance_new(store, mod, &imports, &trap).?;
    defer refs.wasm_instance_delete(inst);

    var exports: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst, &exports);
    defer vec.wasm_extern_vec_delete(&exports);
    var empty_args: c_types.WasmValVec = .{};
    var result_arr = [_]c_types.WasmVal{.{}};
    var results = c_types.WasmValVec{ .size = 1, .data = &result_arr };
    try testing.expect(func.wasm_func_call(
        externs.wasm_extern_as_func(exports.data.?[0]).?,
        &empty_args,
        &results,
    ) == null);
    try testing.expectEqual(@as(i32, 123), result_arr[0].of.i32);
}

test "wasm-c-api: failed AOT table synchronization restores imported table" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm = try aot_compile.compileCoreWasm(
        testing.allocator,
        &test_memory_table_wasm,
        .{},
    );
    defer testing.allocator.free(cwasm);

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    const limits = c_types.WasmLimits{ .min = 2, .max = 4 };
    const table_type = types.wasm_tabletype_new(
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)),
        &limits,
    ).?;
    const table = externs.wasm_table_new(store, table_type, null).?;
    types.wasm_tabletype_delete(table_type);
    defer refs.wasm_table_delete(table);
    const memory_limits = c_types.WasmLimits{ .min = 1, .max = 1 };
    const mt = types.wasm_memorytype_new(&memory_limits).?;
    const memory = externs.wasm_memory_new(store, mt).?;
    types.wasm_memorytype_delete(mt);
    defer refs.wasm_memory_delete(memory);
    const initial = [_]u8{ 0xa1, 0xa2, 0xa3 };
    @memcpy(externs.wasm_memory_data(memory).?[0..3], &initial);

    const Wide = struct {
        fn callback(
            _: ?*const c_types.WasmValVec,
            results: ?*c_types.WasmValVec,
        ) callconv(.c) ?*c_types.WasmTrap {
            results.?.data.?[0] = .{
                .kind = @backingInt(c_types.WasmValKind.i32),
                .of = .{ .i32 = 0 },
            };
            return null;
        }
    };
    var wide_params_arr: [16]?*c_types.WasmValtype = undefined;
    for (&wide_params_arr) |*param| {
        param.* = types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32));
    }
    var wide_results_arr = [_]?*c_types.WasmValtype{
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32)),
    };
    var wide_params: c_types.WasmValtypeVec = .{};
    var wide_results: c_types.WasmValtypeVec = .{};
    vec.wasm_valtype_vec_new(&wide_params, wide_params_arr.len, &wide_params_arr);
    vec.wasm_valtype_vec_new(&wide_results, wide_results_arr.len, &wide_results_arr);
    const wide_type = types.wasm_functype_new(&wide_params, &wide_results).?;
    defer types.wasm_functype_delete(wide_type);
    const wide_func = func.wasm_func_new(store, wide_type, &Wide.callback).?;
    defer refs.wasm_func_delete(wide_func);
    try testing.expect(externs.wasm_table_set(table, 1, refs.wasm_func_as_ref(wide_func)));

    var bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&bytes, cwasm.len, cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&bytes);
    const mod = ext.wamr_module_new_precompiled(store, &bytes).?;
    defer refs.wasm_module_delete(mod);
    var import_arr = [_]?*c_types.WasmExtern{
        externs.wasm_memory_as_extern(memory),
        externs.wasm_table_as_extern(table),
    };
    var imports = c_types.WasmExternVec{ .size = import_arr.len, .data = &import_arr };
    var trap: ?*c_types.WasmTrap = null;
    try testing.expect(instance.wasm_instance_new(store, mod, &imports, &trap) == null);
    try testing.expect(trap != null);
    refs.wasm_trap_delete(trap);

    try testing.expect(externs.wasm_table_get(table, 0) == null);
    const slot_one = externs.wasm_table_get(table, 1).?;
    defer refs.wasm_ref_delete(slot_one);
    try testing.expect(refs.wasm_ref_same(slot_one, refs.wasm_func_as_ref(wide_func)));
    try testing.expectEqualSlices(u8, &initial, externs.wasm_memory_data(memory).?[0..3]);
    try testing.expect(externs.wasm_table_set(table, 0, refs.wasm_func_as_ref(wide_func)));
    try testing.expect(externs.wasm_table_grow(table, 1, refs.wasm_func_as_ref(wide_func)));
}

test "wasm-c-api: AOT active segment remains callable after table synchronization" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm = try aot_compile.compileCoreWasm(
        testing.allocator,
        &test_aot_imported_table_segment_wasm,
        .{},
    );
    defer testing.allocator.free(cwasm);

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    const limits = c_types.WasmLimits{ .min = 1, .max = 4 };
    const table_type = types.wasm_tabletype_new(
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)),
        &limits,
    ).?;
    const table = externs.wasm_table_new(store, table_type, null).?;
    types.wasm_tabletype_delete(table_type);
    defer refs.wasm_table_delete(table);

    var bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&bytes, cwasm.len, cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&bytes);
    const mod = ext.wamr_module_new_precompiled(store, &bytes).?;
    defer refs.wasm_module_delete(mod);
    var import_arr = [_]?*c_types.WasmExtern{externs.wasm_table_as_extern(table)};
    var imports = c_types.WasmExternVec{ .size = 1, .data = &import_arr };
    var trap: ?*c_types.WasmTrap = null;
    const inst = instance.wasm_instance_new(store, mod, &imports, &trap).?;
    defer refs.wasm_instance_delete(inst);

    var exports: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst, &exports);
    defer vec.wasm_extern_vec_delete(&exports);
    var empty_args: c_types.WasmValVec = .{};
    var result_arr = [_]c_types.WasmVal{.{}};
    var results = c_types.WasmValVec{ .size = 1, .data = &result_arr };
    try testing.expect(func.wasm_func_call(
        externs.wasm_extern_as_func(exports.data.?[0]).?,
        &empty_args,
        &results,
    ) == null);
    try testing.expectEqual(@as(i32, 777), result_arr[0].of.i32);
}

test "wasm-c-api: nested AOT callback reads innermost shared global state" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm = try aot_compile.compileCoreWasm(
        testing.allocator,
        &test_aot_nested_global_wasm,
        .{},
    );
    defer testing.allocator.free(cwasm);

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    const global_type = types.wasm_globaltype_new(
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32)),
        @backingInt(c_types.WasmMutability.@"var"),
    ).?;
    const initial = c_types.WasmVal{
        .kind = @backingInt(c_types.WasmValKind.i32),
        .of = .{ .i32 = 0 },
    };
    const global = externs.wasm_global_new(store, global_type, &initial).?;
    types.wasm_globaltype_delete(global_type);
    defer refs.wasm_global_delete(global);

    var bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&bytes, cwasm.len, cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&bytes);
    const mod = ext.wamr_module_new_precompiled(store, &bytes).?;
    defer refs.wasm_module_delete(mod);

    const Observer = struct {
        fn callback(
            env: ?*anyopaque,
            _: ?*const c_types.WasmValVec,
            results: ?*c_types.WasmValVec,
        ) callconv(.c) ?*c_types.WasmTrap {
            const shared_global: *c_types.WasmGlobal = @ptrCast(@alignCast(env.?));
            var value: c_types.WasmVal = .{};
            externs.wasm_global_get(shared_global, &value);
            results.?.data.?[0] = value;
            return null;
        }
    };
    var callback_params: c_types.WasmValtypeVec = .{};
    var callback_results_arr = [_]?*c_types.WasmValtype{
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32)),
    };
    var callback_results: c_types.WasmValtypeVec = .{};
    vec.wasm_valtype_vec_new(&callback_results, 1, &callback_results_arr);
    const callback_type = types.wasm_functype_new(&callback_params, &callback_results).?;
    defer types.wasm_functype_delete(callback_type);
    const observer = func.wasm_func_new_with_env(
        store,
        callback_type,
        &Observer.callback,
        global,
        null,
    ).?;
    defer refs.wasm_func_delete(observer);

    var b_import_arr = [_]?*c_types.WasmExtern{
        externs.wasm_global_as_extern(global),
        externs.wasm_func_as_extern(observer),
    };
    var b_imports = c_types.WasmExternVec{ .size = b_import_arr.len, .data = &b_import_arr };
    var trap: ?*c_types.WasmTrap = null;
    const b_inst = instance.wasm_instance_new(store, mod, &b_imports, &trap).?;
    defer refs.wasm_instance_delete(b_inst);
    var b_exports: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(b_inst, &b_exports);
    defer vec.wasm_extern_vec_delete(&b_exports);
    const b_run = externs.wasm_extern_as_func(b_exports.data.?[0]).?;

    const EnterB = struct {
        fn callback(
            env: ?*anyopaque,
            _: ?*const c_types.WasmValVec,
            results: ?*c_types.WasmValVec,
        ) callconv(.c) ?*c_types.WasmTrap {
            const nested_run: *c_types.WasmFunc = @ptrCast(@alignCast(env.?));
            var nested_arg_arr = [_]c_types.WasmVal{.{
                .kind = @backingInt(c_types.WasmValKind.i32),
                .of = .{ .i32 = 22 },
            }};
            var nested_args = c_types.WasmValVec{ .size = 1, .data = &nested_arg_arr };
            return func.wasm_func_call(nested_run, &nested_args, results);
        }
    };
    const enter_b = func.wasm_func_new_with_env(
        store,
        callback_type,
        &EnterB.callback,
        b_run,
        null,
    ).?;
    defer refs.wasm_func_delete(enter_b);

    var a_import_arr = [_]?*c_types.WasmExtern{
        externs.wasm_global_as_extern(global),
        externs.wasm_func_as_extern(enter_b),
    };
    var a_imports = c_types.WasmExternVec{ .size = a_import_arr.len, .data = &a_import_arr };
    const a_inst = instance.wasm_instance_new(store, mod, &a_imports, &trap).?;
    defer refs.wasm_instance_delete(a_inst);
    var a_exports: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(a_inst, &a_exports);
    defer vec.wasm_extern_vec_delete(&a_exports);

    var outer_arg_arr = [_]c_types.WasmVal{.{
        .kind = @backingInt(c_types.WasmValKind.i32),
        .of = .{ .i32 = 11 },
    }};
    var outer_result_arr = [_]c_types.WasmVal{.{}};
    var outer_args = c_types.WasmValVec{ .size = 1, .data = &outer_arg_arr };
    var outer_results = c_types.WasmValVec{ .size = 1, .data = &outer_result_arr };
    try testing.expect(func.wasm_func_call(
        externs.wasm_extern_as_func(a_exports.data.?[0]).?,
        &outer_args,
        &outer_results,
    ) == null);
    try testing.expectEqual(@as(i32, 22), outer_result_arr[0].of.i32);
}

test "wasm-c-api: AOT C reference reads track live guest state" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    const Observer = struct {
        fn cb(args: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            const fn_ref = args.?.data.?[0].of.ref orelse return refs.wasm_trap_new(null, null);
            if (refs.wasm_ref_as_func(fn_ref) == null) return refs.wasm_trap_new(null, null);
            results.?.data.?[0] = .{
                .kind = @backingInt(c_types.WasmValKind.i32),
                .of = .{ .i32 = 77 },
            };
            return null;
        }
    };
    var observer_params_arr = [_]?*c_types.WasmValtype{
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)),
    };
    var observer_results_arr = [_]?*c_types.WasmValtype{
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32)),
    };
    var observer_params: c_types.WasmValtypeVec = .{};
    var observer_results: c_types.WasmValtypeVec = .{};
    vec.wasm_valtype_vec_new(&observer_params, 1, &observer_params_arr);
    vec.wasm_valtype_vec_new(&observer_results, 1, &observer_results_arr);
    const observer_ft = types.wasm_functype_new(&observer_params, &observer_results).?;
    defer types.wasm_functype_delete(observer_ft);
    const observer = func.wasm_func_new(store, observer_ft, &Observer.cb).?;
    defer refs.wasm_func_delete(observer);

    const cwasm = try aot_compile.compileCoreWasm(testing.allocator, &test_aot_ref_regression_wasm, .{});
    defer testing.allocator.free(cwasm);
    var bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&bytes, cwasm.len, cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&bytes);
    const mod = ext.wamr_module_new_precompiled(store, &bytes).?;
    defer refs.wasm_module_delete(mod);
    var imports_arr = [_]?*c_types.WasmExtern{externs.wasm_func_as_extern(observer)};
    var imports = c_types.WasmExternVec{ .size = 1, .data = &imports_arr };
    var trap: ?*c_types.WasmTrap = null;
    const inst = instance.wasm_instance_new(store, mod, &imports, &trap).?;
    defer refs.wasm_instance_delete(inst);

    var exps: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst, &exps);
    defer vec.wasm_extern_vec_delete(&exps);
    const table = externs.wasm_extern_as_table(exps.data.?[0]).?;
    const get_local = externs.wasm_extern_as_func(exps.data.?[1]).?;
    const send_local = externs.wasm_extern_as_func(exps.data.?[2]).?;
    const return_slot = externs.wasm_extern_as_func(exps.data.?[3]).?;
    const set_null = externs.wasm_extern_as_func(exps.data.?[4]).?;
    const set_local = externs.wasm_extern_as_func(exps.data.?[5]).?;

    var empty_args: c_types.WasmValVec = .{};
    var scalar_result = [_]c_types.WasmVal{.{}};
    var scalar_results = c_types.WasmValVec{ .size = 1, .data = &scalar_result };
    try testing.expect(func.wasm_func_call(send_local, &empty_args, &scalar_results) == null);
    try testing.expectEqual(@as(i32, 77), scalar_result[0].of.i32);

    var ref_result = [_]c_types.WasmVal{.{}};
    var ref_results = c_types.WasmValVec{ .size = 1, .data = &ref_result };
    try testing.expect(func.wasm_func_call(get_local, &empty_args, &ref_results) == null);
    const returned_local = refs.wasm_ref_as_func(ref_result[0].of.ref).?;
    try testing.expect(func.wasm_func_call(returned_local, &empty_args, &scalar_results) == null);
    try testing.expectEqual(@as(i32, 77), scalar_result[0].of.i32);
    refs.wasm_val_delete(&ref_result[0]);
    ref_result[0] = .{};

    const initial_slot = externs.wasm_table_get(table, 0).?;
    defer refs.wasm_ref_delete(initial_slot);
    try testing.expect(func.wasm_func_call(refs.wasm_ref_as_func(initial_slot).?, &empty_args, &scalar_results) == null);
    try testing.expectEqual(@as(i32, 77), scalar_result[0].of.i32);

    const Host = struct {
        fn cb(_: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            results.?.data.?[0] = .{
                .kind = @backingInt(c_types.WasmValKind.i32),
                .of = .{ .i32 = 99 },
            };
            return null;
        }
    };
    var host_params: c_types.WasmValtypeVec = .{};
    var host_results_arr = [_]?*c_types.WasmValtype{
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32)),
    };
    var host_results: c_types.WasmValtypeVec = .{};
    vec.wasm_valtype_vec_new(&host_results, 1, &host_results_arr);
    const host_ft = types.wasm_functype_new(&host_params, &host_results).?;
    defer types.wasm_functype_delete(host_ft);
    const host_fn = func.wasm_func_new(store, host_ft, &Host.cb).?;
    defer refs.wasm_func_delete(host_fn);

    try testing.expect(externs.wasm_table_set(table, 0, refs.wasm_func_as_ref(host_fn)));
    const host_slot = externs.wasm_table_get(table, 0).?;
    defer refs.wasm_ref_delete(host_slot);
    try testing.expect(refs.wasm_ref_same(host_slot, refs.wasm_func_as_ref(host_fn)));

    try testing.expect(func.wasm_func_call(return_slot, &empty_args, &ref_results) == null);
    const returned_host = refs.wasm_ref_as_func(ref_result[0].of.ref).?;
    try testing.expect(refs.wasm_func_same(returned_host, host_fn));
    refs.wasm_val_delete(&ref_result[0]);
    ref_result[0] = .{};

    var no_results: c_types.WasmValVec = .{};
    try testing.expect(func.wasm_func_call(set_null, &empty_args, &no_results) == null);
    try testing.expect(externs.wasm_table_get(table, 0) == null);

    try testing.expect(func.wasm_func_call(set_local, &empty_args, &no_results) == null);
    const replaced_slot = externs.wasm_table_get(table, 0).?;
    defer refs.wasm_ref_delete(replaced_slot);
    try testing.expect(func.wasm_func_call(refs.wasm_ref_as_func(replaced_slot).?, &empty_args, &scalar_results) == null);
    try testing.expectEqual(@as(i32, 77), scalar_result[0].of.i32);

    const global_cwasm = try aot_compile.compileCoreWasm(
        testing.allocator,
        &test_aot_externref_global_mutation_wasm,
        .{},
    );
    defer testing.allocator.free(global_cwasm);
    var global_bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&global_bytes, global_cwasm.len, global_cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&global_bytes);
    const global_mod = ext.wamr_module_new_precompiled(store, &global_bytes).?;
    defer refs.wasm_module_delete(global_mod);

    const foreign = refs.wasm_foreign_new(store).?;
    defer refs.wasm_foreign_delete(foreign);
    const global_type = types.wasm_globaltype_new(
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.externref)),
        @backingInt(c_types.WasmMutability.@"var"),
    ).?;
    const initial_global = c_types.WasmVal{
        .kind = @backingInt(c_types.WasmValKind.externref),
        .of = .{ .ref = refs.wasm_foreign_as_ref(foreign) },
    };
    const global = externs.wasm_global_new(store, global_type, &initial_global).?;
    types.wasm_globaltype_delete(global_type);
    defer refs.wasm_global_delete(global);

    var global_imports_arr = [_]?*c_types.WasmExtern{externs.wasm_global_as_extern(global)};
    var global_imports = c_types.WasmExternVec{ .size = 1, .data = &global_imports_arr };
    const global_inst = instance.wasm_instance_new(store, global_mod, &global_imports, &trap).?;
    defer refs.wasm_instance_delete(global_inst);
    var global_exps: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(global_inst, &global_exps);
    defer vec.wasm_extern_vec_delete(&global_exps);
    const clear = externs.wasm_extern_as_func(global_exps.data.?[0]).?;
    try testing.expect(func.wasm_func_call(clear, &empty_args, &no_results) == null);
    var global_out: c_types.WasmVal = .{};
    externs.wasm_global_get(global, &global_out);
    try testing.expect(global_out.of.ref == null);
}

test "wasm-c-api: guest funcref mutations stay live and cross-store refs are rejected" {
    if (!config.interp or !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const Observer = struct {
        fn cb(args: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            if (refs.wasm_ref_as_func(args.?.data.?[0].of.ref) == null)
                return refs.wasm_trap_new(null, null);
            results.?.data.?[0] = .{
                .kind = @backingInt(c_types.WasmValKind.i32),
                .of = .{ .i32 = 77 },
            };
            return null;
        }
    };

    const interp_eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(interp_eng);
    const interp_store = engine.wasm_store_new(interp_eng).?;
    defer engine.wasm_store_delete(interp_store);

    var observer_params_arr = [_]?*c_types.WasmValtype{
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)),
    };
    var observer_results_arr = [_]?*c_types.WasmValtype{
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32)),
    };
    var observer_params: c_types.WasmValtypeVec = .{};
    var observer_results: c_types.WasmValtypeVec = .{};
    vec.wasm_valtype_vec_new(&observer_params, 1, &observer_params_arr);
    vec.wasm_valtype_vec_new(&observer_results, 1, &observer_results_arr);
    const observer_ft = types.wasm_functype_new(&observer_params, &observer_results).?;
    defer types.wasm_functype_delete(observer_ft);
    const observer = func.wasm_func_new(interp_store, observer_ft, &Observer.cb).?;
    defer refs.wasm_func_delete(observer);

    var boundary_bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(
        &boundary_bytes,
        test_aot_ref_regression_wasm.len,
        &test_aot_ref_regression_wasm,
    );
    defer vec.wasm_byte_vec_delete(&boundary_bytes);
    const boundary_mod = module.wasm_module_new(interp_store, &boundary_bytes).?;
    defer refs.wasm_module_delete(boundary_mod);
    var boundary_imports_arr = [_]?*c_types.WasmExtern{externs.wasm_func_as_extern(observer)};
    var boundary_imports = c_types.WasmExternVec{ .size = 1, .data = &boundary_imports_arr };
    var trap: ?*c_types.WasmTrap = null;
    const boundary_inst = instance.wasm_instance_new(interp_store, boundary_mod, &boundary_imports, &trap).?;
    defer refs.wasm_instance_delete(boundary_inst);
    var boundary_exps: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(boundary_inst, &boundary_exps);
    defer vec.wasm_extern_vec_delete(&boundary_exps);

    var empty_args: c_types.WasmValVec = .{};
    var scalar_result = [_]c_types.WasmVal{.{}};
    var scalar_results = c_types.WasmValVec{ .size = 1, .data = &scalar_result };
    const get_local = externs.wasm_extern_as_func(boundary_exps.data.?[1]).?;
    const send_local = externs.wasm_extern_as_func(boundary_exps.data.?[2]).?;
    try testing.expect(func.wasm_func_call(send_local, &empty_args, &scalar_results) == null);
    try testing.expectEqual(@as(i32, 77), scalar_result[0].of.i32);
    var ref_result = [_]c_types.WasmVal{.{}};
    var ref_results = c_types.WasmValVec{ .size = 1, .data = &ref_result };
    try testing.expect(func.wasm_func_call(get_local, &empty_args, &ref_results) == null);
    const local_ref = refs.wasm_ref_as_func(ref_result[0].of.ref).?;
    try testing.expect(func.wasm_func_call(local_ref, &empty_args, &scalar_results) == null);
    try testing.expectEqual(@as(i32, 77), scalar_result[0].of.i32);
    refs.wasm_val_delete(&ref_result[0]);

    var global_bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(
        &global_bytes,
        test_funcref_global_mutation_wasm.len,
        &test_funcref_global_mutation_wasm,
    );
    defer vec.wasm_byte_vec_delete(&global_bytes);
    const global_mod = module.wasm_module_new(interp_store, &global_bytes).?;
    defer refs.wasm_module_delete(global_mod);
    var no_imports: c_types.WasmExternVec = .{};
    const global_inst = instance.wasm_instance_new(interp_store, global_mod, &no_imports, &trap).?;
    defer refs.wasm_instance_delete(global_inst);
    var global_exps: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(global_inst, &global_exps);
    defer vec.wasm_extern_vec_delete(&global_exps);
    const global = externs.wasm_extern_as_global(global_exps.data.?[0]).?;
    const fn_a = externs.wasm_extern_as_func(global_exps.data.?[1]).?;
    const fn_b = externs.wasm_extern_as_func(global_exps.data.?[2]).?;
    const clear_global = externs.wasm_extern_as_func(global_exps.data.?[3]).?;
    const set_global_b = externs.wasm_extern_as_func(global_exps.data.?[4]).?;
    const set_a = c_types.WasmVal{
        .kind = @backingInt(c_types.WasmValKind.funcref),
        .of = .{ .ref = refs.wasm_func_as_ref(fn_a) },
    };
    externs.wasm_global_set(global, &set_a);
    var no_results: c_types.WasmValVec = .{};
    try testing.expect(func.wasm_func_call(clear_global, &empty_args, &no_results) == null);
    var global_out: c_types.WasmVal = .{};
    externs.wasm_global_get(global, &global_out);
    try testing.expect(global_out.of.ref == null);

    externs.wasm_global_set(global, &set_a);
    try testing.expect(func.wasm_func_call(set_global_b, &empty_args, &no_results) == null);
    externs.wasm_global_get(global, &global_out);
    defer refs.wasm_val_delete(&global_out);
    try testing.expect(refs.wasm_func_same(refs.wasm_ref_as_func(global_out.of.ref).?, fn_b));

    const table_limits = c_types.WasmLimits{ .min = 1, .max = 4 };
    const table_type = types.wasm_tabletype_new(
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)),
        &table_limits,
    ).?;
    const shared_table = externs.wasm_table_new(
        interp_store,
        table_type,
        refs.wasm_func_as_ref(fn_a),
    ).?;
    types.wasm_tabletype_delete(table_type);
    defer refs.wasm_table_delete(shared_table);

    var mutator_bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(
        &mutator_bytes,
        test_interp_table_mutator_wasm.len,
        &test_interp_table_mutator_wasm,
    );
    defer vec.wasm_byte_vec_delete(&mutator_bytes);
    const mutator_mod = module.wasm_module_new(interp_store, &mutator_bytes).?;
    defer refs.wasm_module_delete(mutator_mod);
    var mutator_imports_arr = [_]?*c_types.WasmExtern{externs.wasm_table_as_extern(shared_table)};
    var mutator_imports = c_types.WasmExternVec{ .size = 1, .data = &mutator_imports_arr };
    const mutator_inst = instance.wasm_instance_new(interp_store, mutator_mod, &mutator_imports, &trap).?;
    defer refs.wasm_instance_delete(mutator_inst);
    var mutator_exps: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(mutator_inst, &mutator_exps);
    defer vec.wasm_extern_vec_delete(&mutator_exps);
    try testing.expect(func.wasm_func_call(
        externs.wasm_extern_as_func(mutator_exps.data.?[0]).?,
        &empty_args,
        &no_results,
    ) == null);
    try testing.expect(externs.wasm_table_get(shared_table, 0) == null);

    const aot_compile = @import("../../component/aot_compile.zig");
    const caller_cwasm = try aot_compile.compileCoreWasm(
        testing.allocator,
        &test_table_caller_wasm,
        .{},
    );
    defer testing.allocator.free(caller_cwasm);
    var caller_bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&caller_bytes, caller_cwasm.len, caller_cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&caller_bytes);
    const caller_mod = ext.wamr_module_new_precompiled(interp_store, &caller_bytes).?;
    defer refs.wasm_module_delete(caller_mod);
    var caller_imports_arr = [_]?*c_types.WasmExtern{externs.wasm_table_as_extern(shared_table)};
    var caller_imports = c_types.WasmExternVec{ .size = 1, .data = &caller_imports_arr };
    // With the JIT, this store compiles the mutator too, and compiled instances may share a table.
    if (comptime !config.jit) {
        trap = null;
        try testing.expect(instance.wasm_instance_new(interp_store, caller_mod, &caller_imports, &trap) == null);
        try testing.expect(trap != null);
        refs.wasm_trap_delete(trap);
    }

    const aot_eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(aot_eng);
    const aot_store = engine.wasm_store_new(aot_eng).?;
    defer engine.wasm_store_delete(aot_store);
    const global_cwasm = try aot_compile.compileCoreWasm(
        testing.allocator,
        &test_funcref_global_mutation_wasm,
        .{},
    );
    defer testing.allocator.free(global_cwasm);
    var aot_global_bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&aot_global_bytes, global_cwasm.len, global_cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&aot_global_bytes);
    const aot_global_mod = ext.wamr_module_new_precompiled(aot_store, &aot_global_bytes).?;
    defer refs.wasm_module_delete(aot_global_mod);
    const aot_global_inst = instance.wasm_instance_new(aot_store, aot_global_mod, &no_imports, &trap).?;
    defer refs.wasm_instance_delete(aot_global_inst);
    var aot_global_exps: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(aot_global_inst, &aot_global_exps);
    defer vec.wasm_extern_vec_delete(&aot_global_exps);
    const aot_global = externs.wasm_extern_as_global(aot_global_exps.data.?[0]).?;
    const aot_set_b = externs.wasm_extern_as_func(aot_global_exps.data.?[4]).?;
    try testing.expect(func.wasm_func_call(aot_set_b, &empty_args, &no_results) == null);
    var aot_global_out: c_types.WasmVal = .{};
    externs.wasm_global_get(aot_global, &aot_global_out);
    defer refs.wasm_val_delete(&aot_global_out);
    const aot_b = refs.wasm_ref_as_func(aot_global_out.of.ref).?;
    try testing.expect(func.wasm_func_call(aot_b, &empty_args, &scalar_results) == null);
    try testing.expectEqual(@as(i32, 22), scalar_result[0].of.i32);

    const foreign_store = engine.wasm_store_new(aot_eng).?;
    defer engine.wasm_store_delete(foreign_store);
    const foreign_fn = externs.wasm_extern_as_func(aot_global_exps.data.?[1]).?;
    const foreign_val = c_types.WasmVal{
        .kind = @backingInt(c_types.WasmValKind.funcref),
        .of = .{ .ref = refs.wasm_func_as_ref(foreign_fn) },
    };
    const foreign_global_type = types.wasm_globaltype_new(
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)),
        @backingInt(c_types.WasmMutability.@"var"),
    ).?;
    try testing.expect(externs.wasm_global_new(foreign_store, foreign_global_type, &foreign_val) == null);
    const null_funcref = c_types.WasmVal{
        .kind = @backingInt(c_types.WasmValKind.funcref),
        .of = .{ .ref = null },
    };
    const foreign_global = externs.wasm_global_new(foreign_store, foreign_global_type, &null_funcref).?;
    types.wasm_globaltype_delete(foreign_global_type);
    defer refs.wasm_global_delete(foreign_global);
    externs.wasm_global_set(foreign_global, &foreign_val);
    var foreign_global_out: c_types.WasmVal = .{};
    externs.wasm_global_get(foreign_global, &foreign_global_out);
    try testing.expect(foreign_global_out.of.ref == null);

    const foreign_table_type = types.wasm_tabletype_new(
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)),
        &table_limits,
    ).?;
    try testing.expect(externs.wasm_table_new(
        foreign_store,
        foreign_table_type,
        refs.wasm_func_as_ref(foreign_fn),
    ) == null);
    const foreign_table = externs.wasm_table_new(foreign_store, foreign_table_type, null).?;
    types.wasm_tabletype_delete(foreign_table_type);
    defer refs.wasm_table_delete(foreign_table);
    try testing.expect(!externs.wasm_table_set(
        foreign_table,
        0,
        refs.wasm_func_as_ref(foreign_fn),
    ));
    try testing.expect(!externs.wasm_table_grow(
        foreign_table,
        1,
        refs.wasm_func_as_ref(foreign_fn),
    ));
}

/// Load `wasm` as it is, or compiled ahead of time.
fn loadModule(store: *c_types.WasmStore, wasm: []const u8, precompiled: bool) !*c_types.WasmModule {
    if (!precompiled) return module.wasm_module_new(store, &.{ .size = wasm.len, .data = @constCast(wasm.ptr) }).?;
    const aot_compile = @import("../../component/aot_compile.zig");
    const compiled = try aot_compile.compileCoreWasm(testing.allocator, wasm, .{ .pass_preset = .fast });
    defer testing.allocator.free(compiled);
    return ext.wamr_module_new_precompiled(store, &.{ .size = compiled.len, .data = compiled.ptr }).?;
}

const can_run_precompiled = config.aot and (builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .aarch64);

fn expectTrapMessage(expected: []const u8, trap: ?*c_types.WasmTrap) !void {
    var message: c_types.WasmByteVec = .{};
    refs.wasm_trap_message(trap, &message);
    defer vec.wasm_byte_vec_delete(&message);
    try testing.expectEqualStrings(expected, std.mem.trimEnd(u8, message.slice(), "\x00"));
}

test "wasm-c-api: a WASI import is only bound with the type of the WASI function" {
    const i32_type = 0x7f;
    const i64_type = 0x7e;
    const Case = struct { name: *const [8]u8 = "fd_close", param: u8 = i32_type, result: u8 = i32_type, message: ?[]const u8 = null };
    const cases = [_]Case{
        .{},
        .{ .param = i64_type, .message = "incompatible WASI import function signature" },
        .{ .result = i64_type, .message = "incompatible WASI import function signature" },
        .{ .name = "fd_other", .message = "unresolved WASI import function" },
    };
    for (cases) |case| {
        // (module (import "wasi_snapshot_preview1" NAME (func (param PARAM) (result RESULT))))
        const wasm = "\x00asm\x01\x00\x00\x00\x01\x06\x01\x60\x01" ++ [_]u8{case.param} ++ "\x01" ++ [_]u8{case.result} ++
            "\x02\x23\x01\x16wasi_snapshot_preview1\x08" ++ case.name.* ++ "\x00\x00";
        const eng = engine.wasm_engine_new().?;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng).?;
        defer engine.wasm_store_delete(store);
        for ([_]bool{ false, true }) |precompiled| {
            if (precompiled and comptime !can_run_precompiled) continue;
            errdefer std.debug.print("{s} precompiled={}\n", .{ case.name, precompiled });
            const mod = try loadModule(store, wasm, precompiled);
            defer refs.wasm_module_delete(mod);

            // Bound by the runtime.
            var trap: ?*c_types.WasmTrap = null;
            const inst = ext.wamr_instance_new_wasi(store, mod, wasi.wasi_config_new(), null, &trap);
            defer if (inst) |i| refs.wasm_instance_delete(i);
            defer if (trap) |t| refs.wasm_trap_delete(t);
            try testing.expectEqual(case.message == null, inst != null);
            if (case.message) |expected| try expectTrapMessage(expected, trap);

            // Bound by the caller.
            var import_types: c_types.WasmImporttypeVec = .{};
            module.wasm_module_imports(mod, &import_types);
            defer vec.wasm_importtype_vec_delete(&import_types);
            const wi = wasi.wasi_instance_new(store, null, wasi.wasi_config_new(), null).?;
            defer wasi.wasi_instance_delete(wi);
            const bound = wasi.wasi_instance_bind_import(wi, import_types.data.?[0]);
            defer if (bound) |b| refs.wasm_extern_delete(b);
            try testing.expectEqual(case.message == null, bound != null);

            // Not bound: neither a null entry nor a missing one is an import.
            var entries = [_]?*c_types.WasmExtern{null};
            for ([_]?*const c_types.WasmExternVec{ null, &.{}, &.{ .size = 1, .data = &entries } }) |imports| {
                try testing.expect(instance.wasm_instance_new(store, mod, imports, null) == null);
            }
        }
    }
}

test "wasm-c-api: the imports vector has one entry for each import of the module" {
    // (module)
    const no_imports = "\x00asm\x01\x00\x00\x00";
    // (module (import "wasi_snapshot_preview1" "fd_close" (func (param i32) (result i32)))
    //         (import "wasi_snapshot_preview1" "sched_yield" (func (result i32))))
    const two_imports = no_imports ++ "\x01\x0a\x02\x60\x01\x7f\x01\x7f\x60\x00\x01\x7f" ++
        "\x02\x48\x02\x16wasi_snapshot_preview1\x08fd_close\x00\x00\x16wasi_snapshot_preview1\x0bsched_yield\x00\x01";
    const missing = "missing function import";
    const Case = struct {
        wasm: []const u8,
        /// Null passes no vector.
        size: ?usize,
        message: ?[]const u8 = null,
        /// The message when WASI provides what the caller does not pass.
        wasi_message: ?[]const u8 = null,
    };
    const cases = [_]Case{
        .{ .wasm = no_imports, .size = null },
        .{ .wasm = no_imports, .size = 0 },
        .{ .wasm = no_imports, .size = 1, .message = "expected 0 imports, found 1", .wasi_message = "expected 0 imports, found 1" },
        .{ .wasm = two_imports, .size = null, .message = missing },
        .{ .wasm = two_imports, .size = 0, .message = missing },
        .{ .wasm = two_imports, .size = 1, .message = "expected 2 imports, found 1", .wasi_message = "expected 2 imports, found 1" },
        .{ .wasm = two_imports, .size = 2, .message = missing },
        .{ .wasm = two_imports, .size = 3, .message = "expected 2 imports, found 3", .wasi_message = "expected 2 imports, found 3" },
    };
    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);
    for (cases) |case| for ([_]bool{ false, true }) |precompiled| {
        if (precompiled and comptime !can_run_precompiled) continue;
        errdefer std.debug.print("{d} bytes, vector {?d}, precompiled={}\n", .{ case.wasm.len, case.size, precompiled });
        const mod = try loadModule(store, case.wasm, precompiled);
        defer refs.wasm_module_delete(mod);
        var entries: [3]?*c_types.WasmExtern = @splat(null);
        const vector: c_types.WasmExternVec = .{ .size = case.size orelse 0, .data = &entries };
        const imports = if (case.size == null) null else &vector;
        for ([_]bool{ false, true }, [_]?[]const u8{ case.message, case.wasi_message }) |with_wasi, message| {
            var trap: ?*c_types.WasmTrap = null;
            const inst = if (with_wasi)
                ext.wamr_instance_new_wasi(store, mod, wasi.wasi_config_new(), imports, &trap)
            else
                instance.wasm_instance_new(store, mod, imports, &trap);
            defer if (inst) |i| refs.wasm_instance_delete(i);
            defer if (trap) |t| refs.wasm_trap_delete(t);
            try testing.expectEqual(message == null, inst != null);
            if (message) |expected| try expectTrapMessage(expected, trap);
        }
    };
}
