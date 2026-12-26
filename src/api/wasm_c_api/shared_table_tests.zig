//! Functions in a table or global that two compiled instances use keep their owner.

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
const ext = @import("ext.zig");

const testing = std.testing;

const supported = config.aot and (builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .aarch64);

const Store = struct {
    engine: *c_types.WasmEngine,
    store: *c_types.WasmStore,
    modules: [4]?*c_types.WasmModule = @splat(null),
    module_count: usize = 0,
    instances: [4]?*c_types.WasmInstance = @splat(null),
    exports: [4]c_types.WasmExternVec = @splat(.{}),
    count: usize = 0,

    fn init() Store {
        const eng = engine.wasm_engine_new().?;
        return .{ .engine = eng, .store = engine.wasm_store_new(eng).? };
    }

    fn deinit(self: *Store) void {
        var i = self.count;
        while (i > 0) {
            i -= 1;
            vec.wasm_extern_vec_delete(&self.exports[i]);
            refs.wasm_instance_delete(self.instances[i]);
        }
        for (self.modules[0..self.module_count]) |module| refs.wasm_module_delete(module);
        engine.wasm_store_delete(self.store);
        engine.wasm_engine_delete(self.engine);
    }

    /// `wasm` compiled with full optimization.
    fn load(self: *Store, wasm: []const u8) !*c_types.WasmModule {
        const aot_compile = @import("../../component/aot_compile.zig");
        const cwasm = try aot_compile.compileCoreWasm(testing.allocator, wasm, .{});
        defer testing.allocator.free(cwasm);
        var bytes: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&bytes, cwasm.len, cwasm.ptr);
        defer vec.wasm_byte_vec_delete(&bytes);
        const module = ext.wamr_module_new_precompiled(self.store, &bytes) orelse return error.TestUnexpectedResult;
        self.modules[self.module_count] = module;
        self.module_count += 1;
        return module;
    }

    /// Returns the index of the exports of the new instance.
    fn instantiate(self: *Store, wasm: []const u8, imports: []const ?*c_types.WasmExtern) !usize {
        const module = try self.load(wasm);
        var list = c_types.WasmExternVec{ .size = imports.len, .data = @constCast(imports.ptr) };
        var trap: ?*c_types.WasmTrap = null;
        const index = self.count;
        self.instances[index] = instance.wasm_instance_new(self.store, module, &list, &trap) orelse {
            if (trap) |t| refs.wasm_trap_delete(t);
            return error.TestUnexpectedResult;
        };
        instance.wasm_instance_exports(self.instances[index], &self.exports[index]);
        self.count += 1;
        return index;
    }

    fn get(self: *Store, index: usize, field: usize) *c_types.WasmExtern {
        return self.exports[index].data.?[field].?;
    }

    fn call(self: *Store, index: usize, field: usize) !c_types.WasmVal {
        return callFunc(externs.wasm_extern_as_func(self.get(index, field)).?);
    }
};

fn callFunc(f: *c_types.WasmFunc) !c_types.WasmVal {
    var no_args: c_types.WasmValVec = .{};
    var result = [_]c_types.WasmVal{.{}};
    var results = c_types.WasmValVec{ .size = func.wasm_func_result_arity(f), .data = &result };
    if (func.wasm_func_call(f, &no_args, &results)) |trap| {
        refs.wasm_trap_delete(trap);
        return error.TestUnexpectedResult;
    }
    return result[0];
}

fn hostFunc(store: *c_types.WasmStore, param: ?c_types.WasmValKind, result: ?c_types.WasmValKind, callback: c_types.WasmFuncCallback) *c_types.WasmFunc {
    var params: c_types.WasmValtypeVec = .{};
    var results: c_types.WasmValtypeVec = .{};
    if (param) |kind| {
        var one = [_]?*c_types.WasmValtype{types.wasm_valtype_new(@backingInt(kind))};
        vec.wasm_valtype_vec_new(&params, 1, &one);
    }
    if (result) |kind| {
        var one = [_]?*c_types.WasmValtype{types.wasm_valtype_new(@backingInt(kind))};
        vec.wasm_valtype_vec_new(&results, 1, &one);
    }
    const function_type = types.wasm_functype_new(&params, &results).?;
    defer types.wasm_functype_delete(function_type);
    return func.wasm_func_new(store, function_type, callback).?;
}

fn funcrefGlobal(store: *c_types.WasmStore, function: *c_types.WasmFunc) ?*c_types.WasmGlobal {
    const global_type = types.wasm_globaltype_new(types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)), @backingInt(c_types.WasmMutability.@"var")).?;
    defer types.wasm_globaltype_delete(global_type);
    const value = c_types.WasmVal{ .kind = @backingInt(c_types.WasmValKind.funcref), .of = .{ .ref = refs.wasm_func_as_ref(function) } };
    return externs.wasm_global_new(store, global_type, &value);
}

test "wasm-c-api: a host global with a compiled function calls it in its owner" {
    if (comptime !supported) return error.SkipZigTest;
    var s = Store.init();
    defer s.deinit();
    // Owner exports: fa, set, get_priv. Its code changes a private funcref global first.
    const owner = try s.instantiate(@embedFile("capi_global_owner"), &.{});
    _ = try s.call(owner, 1);
    const global = funcrefGlobal(s.store, externs.wasm_extern_as_func(s.get(owner, 0)).?).?;
    defer refs.wasm_global_delete(global);
    const importer = try s.instantiate(@embedFile("capi_global_importer"), &.{externs.wasm_global_as_extern(global)});
    try testing.expectEqual(@as(i32, 10), (try s.call(importer, 0)).of.i32);
    // The owner got its thunks just now and still has the function its code stored.
    try testing.expectEqual(@as(i32, 2), (try s.call(owner, 2)).of.i32);

    // A host function has no compiled owner.
    const Host = struct {
        fn seven(_: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            results.?.data.?[0] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 7 } };
            return null;
        }
    };
    const host = hostFunc(s.store, null, .i32, &Host.seven);
    defer refs.wasm_func_delete(host);
    const host_global = funcrefGlobal(s.store, host).?;
    defer refs.wasm_global_delete(host_global);
    try testing.expectError(error.TestUnexpectedResult, s.instantiate(@embedFile("capi_global_importer"), &.{externs.wasm_global_as_extern(host_global)}));
}

fn compiledInstance(store: *Store, index: usize) *const @import("../../runtime/aot/runtime.zig").AotInstance {
    return instance.InstanceObj.fromC(store.instances[index]).?.aot_inst.?;
}

test "wasm-c-api: a function global that is null after a call keeps its owner" {
    if (comptime !supported) return error.SkipZigTest;
    var s = Store.init();
    defer s.deinit();
    // Owner exports: g, noop, store. Importer exports: call.
    const owner = try s.instantiate(@embedFile("capi_null_owner"), &.{});
    // At the end of this call the global is null and names no owner.
    _ = try s.call(owner, 1);
    const importer = try s.instantiate(@embedFile("capi_global_caller"), &.{s.get(owner, 0)});
    _ = try s.call(owner, 2);
    try testing.expectEqual(@as(i32, 10), (try s.call(importer, 0)).of.i32);
}

test "wasm-c-api: instances that import a host function global have their thunks before they run" {
    if (comptime !supported) return error.SkipZigTest;
    // The user stores its function before the importer exists, or after the host gave back its handle.
    for ([_]bool{ true, false }) |store_first| {
        errdefer std.debug.print("store first: {}\n", .{store_first});
        var s = Store.init();
        defer s.deinit();
        const global_type = types.wasm_globaltype_new(types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)), @backingInt(c_types.WasmMutability.@"var")).?;
        defer types.wasm_globaltype_delete(global_type);
        const null_value = c_types.WasmVal{ .kind = @backingInt(c_types.WasmValKind.funcref), .of = .{ .ref = null } };
        var global: ?*c_types.WasmGlobal = externs.wasm_global_new(s.store, global_type, &null_value).?;
        defer if (global) |g| refs.wasm_global_delete(g);
        // User exports: store. Importer exports: call.
        const user = try s.instantiate(@embedFile("capi_host_global_user"), &.{externs.wasm_global_as_extern(global)});
        try testing.expect(compiledInstance(&s, user).context_thunk_pool != null);
        if (store_first) _ = try s.call(user, 0);
        const importer = try s.instantiate(@embedFile("capi_global_importer"), &.{externs.wasm_global_as_extern(global)});
        try testing.expect(compiledInstance(&s, importer).context_thunk_pool != null);
        refs.wasm_global_delete(global);
        global = null;
        if (!store_first) _ = try s.call(user, 0);
        try testing.expectEqual(@as(i32, 10), (try s.call(importer, 0)).of.i32);
    }
}

/// The host callback that instantiates the importer while the owner runs.
const Reentry = struct {
    var store: ?*c_types.WasmStore = null;
    var module: ?*c_types.WasmModule = null;
    var import: ?*c_types.WasmExtern = null;
    var importer: ?*c_types.WasmInstance = null;

    fn make(_: ?*const c_types.WasmValVec, _: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
        var imports = [_]?*c_types.WasmExtern{import};
        var list = c_types.WasmExternVec{ .size = imports.len, .data = &imports };
        var trap: ?*c_types.WasmTrap = null;
        importer = instance.wasm_instance_new(store, module, &list, &trap) orelse
            return trap orelse refs.wasm_trap_new(null, null);
        return null;
    }
};

test "wasm-c-api: a function held while the host shares its table or global enters its owner" {
    if (comptime !supported) return error.SkipZigTest;
    // Owners export the global or table, then to-global or to-argument; the global's importer exports call-global.
    const cases = [_]struct { owner: []const u8, importer: []const u8 }{
        .{ .owner = @embedFile("capi_late_global_owner"), .importer = @embedFile("capi_late_global_importer") },
        .{ .owner = @embedFile("capi_late_table_owner"), .importer = @embedFile("capi_late_table_importer") },
    };
    for (cases, 0..) |case, n| {
        errdefer std.debug.print("case {d}\n", .{n});
        var s = Store.init();
        defer s.deinit();
        Reentry.store = s.store;
        Reentry.module = try s.load(case.importer);
        Reentry.importer = null;
        const make = hostFunc(s.store, null, null, &Reentry.make);
        defer refs.wasm_func_delete(make);
        const owner = try s.instantiate(case.owner, &.{externs.wasm_func_as_extern(make)});
        Reentry.import = s.get(owner, 0);
        const result = try s.call(owner, 1);
        const importer = Reentry.importer orelse return error.TestUnexpectedResult;
        defer refs.wasm_instance_delete(importer);
        if (n == 1) {
            try testing.expectEqual(@as(i32, 10), result.of.i32);
        } else {
            var exports: c_types.WasmExternVec = .{};
            instance.wasm_instance_exports(importer, &exports);
            defer vec.wasm_extern_vec_delete(&exports);
            try testing.expectEqual(@as(i32, 10), (try callFunc(externs.wasm_extern_as_func(exports.data.?[0]).?)).of.i32);
        }
    }
}

test "wasm-c-api: functions in a host table that two instances share enter their owner" {
    if (comptime !supported) return error.SkipZigTest;
    var s = Store.init();
    defer s.deinit();
    const limits = c_types.WasmLimits{ .min = 2, .max = 4 };
    const table_type = types.wasm_tabletype_new(types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)), &limits).?;
    const table = externs.wasm_table_new(s.store, table_type, null).?;
    types.wasm_tabletype_delete(table_type);
    defer refs.wasm_table_delete(table);
    const imports = [_]?*c_types.WasmExtern{externs.wasm_table_as_extern(table)};

    const Observer = struct {
        // 7 for a function of the owner, as the host sees it.
        fn cb(args: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            const f = refs.wasm_ref_as_func(args.?.data.?[0].of.ref) orelse return refs.wasm_trap_new(null, null);
            results.?.data.?[0] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = @intCast(func.wasm_func_result_arity(f) * 7) } };
            return null;
        }
    };
    const observer = hostFunc(s.store, .funcref, .i32, &Observer.cb);
    defer refs.wasm_func_delete(observer);

    // Owner exports: put, get, fa. Importer exports: call0, get, call1, observe0.
    const owner = try s.instantiate(@embedFile("capi_table_owner"), &imports);
    // The host stores the owner's function while the owner is the only instance of the table.
    try testing.expect(externs.wasm_table_set(table, 1, refs.wasm_func_as_ref(externs.wasm_extern_as_func(s.get(owner, 2)))));
    const importer = try s.instantiate(@embedFile("capi_table_importer"), &.{ imports[0], externs.wasm_func_as_extern(observer) });
    try testing.expectEqual(@as(i32, 10), (try s.call(importer, 2)).of.i32);

    _ = try s.call(owner, 0);
    try testing.expectEqual(@as(i32, 10), (try s.call(importer, 0)).of.i32);
    // The owner's function in a result and in an argument of a host function.
    const returned = try s.call(importer, 1);
    try testing.expectEqual(@backingInt(c_types.WasmValKind.funcref), returned.kind);
    const ref = returned.of.ref orelse return error.TestUnexpectedResult;
    defer refs.wasm_ref_delete(ref);
    try testing.expectEqual(@as(i32, 7), (try s.call(importer, 3)).of.i32);
}
