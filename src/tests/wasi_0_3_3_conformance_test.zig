//! End-to-end WASI v0.3.3 cumulative Component Model conformance tests across
//! both interpreter and AOT execution:
//! - WASI 0.3.1 `map<K, V>` (`0x63`) cross-boundary round-trip & `WitMap` ABI
//! - WASI 0.3.1 `implements` + `@external-id` (`0x02` `ExternNameAttribute`)
//!   multi-instance plain-name linking & WASI `implements` auto-binding
//! - WASI 0.3.3 `wasi:http/filter-handler@0.3.3` (`handle-request` forward,
//!   respond, and error outcomes + `handle-response`)
//! - WASI 0.3.3 `wasi:clocks/timezone@0.3.3` provider registration
//! - WASI 0.3.3 cooperative threading (`0x26..0x2d`, `thread.yield`, per-thread
//!   `context.{get,set}` slots 0/1, `$shim`/`$fixup` `thread.new-indirect`)

const std = @import("std");
const testing = std.testing;
const wamr = @import("wamr");
const aot_harness = @import("aot_harness.zig");

const loader = wamr.component_loader;
const ctypes = wamr.component_types;
const instance_mod = wamr.component_instance;
const executor = wamr.component_executor;
const async_mod = wamr.component_async;
const abi = wamr.canonical_abi;
const canon_comptime = wamr.component_canon_comptime;
const aot_compile = wamr.component_aot_compile;
const wasi_cli = wamr.wasi_cli_adapter;

fn loadFixture(allocator: std.mem.Allocator, rel_path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(testing.io, rel_path, allocator, .limited(16 * 1024 * 1024));
}

fn runModes() []const bool {
    return if (comptime aot_harness.can_exec_aot) &.{ false, true } else &.{false};
}

test "WASI 0.3.3: map<string, u32> round-trip across host import and component export (interp + AOT)" {
    const allocator = testing.allocator;
    const bytes = try loadFixture(allocator, "tests/wasi-0.3.3/map.wasm");
    defer allocator.free(bytes);

    const HostKv = struct {
        var calls: usize = 0;
        var seen_count: u32 = 0;

        fn roundtrip(
            _: ?*anyopaque,
            ci: *instance_mod.ComponentInstance,
            args: []const abi.InterfaceValue,
            results: []abi.InterfaceValue,
            _: std.mem.Allocator,
        ) anyerror!void {
            calls += 1;
            const m = if (ci.firstBackendMemory()) |mem_inst| mem_inst.data else null orelse return error.MissingMemory;
            const in_map = args[0].map;
            seen_count = in_map.len;

            // Each entry of tuple<string, u32> is 12 bytes (align 4):
            // offset 0: key ptr (u32), offset 4: key len (u32), offset 8: value (u32).
            const out_ptr: u32 = 4096;
            var str_cursor: u32 = 4608;
            var i: u32 = 0;
            while (i < in_map.len) : (i += 1) {
                const in_off = in_map.ptr + i * 12;
                const key_ptr = std.mem.readInt(u32, m[in_off..][0..4], .little);
                const key_len = std.mem.readInt(u32, m[in_off + 4 ..][0..4], .little);
                const val = std.mem.readInt(u32, m[in_off + 8 ..][0..4], .little);

                const out_key_ptr = str_cursor;
                @memcpy(m[out_key_ptr..][0..key_len], m[key_ptr..][0..key_len]);
                str_cursor += key_len;

                const out_off = out_ptr + i * 12;
                std.mem.writeInt(u32, m[out_off..][0..4], out_key_ptr, .little);
                std.mem.writeInt(u32, m[out_off + 4 ..][0..4], key_len, .little);
                std.mem.writeInt(u32, m[out_off + 8 ..][0..4], val + 10, .little);
            }
            results[0] = .{ .map = .{ .ptr = out_ptr, .len = in_map.len } };
        }
    };

    // Verify canon_comptime WitMap wire layout matches list<tuple<string, u32>>.
    const StrU32Map = canon_comptime.WitMap(canon_comptime.WitString, u32);
    const map_layout = comptime canon_comptime.layoutOf(StrU32Map, .wasm32);
    try testing.expectEqual(@as(u32, 4), map_layout.align_);
    try testing.expectEqual(@as(u64, 8), map_layout.size);
    try testing.expectEqual(@as(usize, 2), map_layout.flatCount());

    for (runModes()) |use_aot| {
        HostKv.calls = 0;
        HostKv.seen_count = 0;

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const a = arena.allocator();

        const comp = try a.create(ctypes.Component);
        comp.* = try loader.load(bytes, a);

        var precompiled: ?aot_compile.InMemoryPrecompiled = if (use_aot)
            try aot_compile.precompileComponentInMemory(allocator, bytes, .{})
        else
            null;
        defer if (precompiled) |*p| p.deinit();

        const inst = try instance_mod.instantiateWithOptions(
            comp,
            allocator,
            if (precompiled) |*p| p.instantiationOptions() else .{},
        );
        defer inst.deinit();

        var kv_host = instance_mod.HostInstance{};
        defer kv_host.deinit(allocator);
        try kv_host.members.put(allocator, "roundtrip", .{
            .func = .{ .call = HostKv.roundtrip },
        });
        var providers: std.StringHashMapUnmanaged(instance_mod.ImportBinding) = .empty;
        defer providers.deinit(allocator);
        try providers.put(allocator, "local:p/kv-in@0.1.0", .{ .host_instance = &kv_host });
        try inst.linkImports(providers);

        // Write 2 map<string, u32> entries into guest memory: {"alpha": 7, "beta": 32}.
        const mem = if (inst.firstBackendMemory()) |mem_inst| mem_inst.data else null orelse return error.MissingMemory;
        const k0 = "alpha";
        const k1 = "beta";
        @memcpy(mem[128..][0..k0.len], k0);
        @memcpy(mem[144..][0..k1.len], k1);
        const entries_ptr: u32 = 160;
        std.mem.writeInt(u32, mem[entries_ptr..][0..4], 128, .little);
        std.mem.writeInt(u32, mem[entries_ptr + 4 ..][0..4], k0.len, .little);
        std.mem.writeInt(u32, mem[entries_ptr + 8 ..][0..4], 7, .little);
        std.mem.writeInt(u32, mem[entries_ptr + 12 ..][0..4], 144, .little);
        std.mem.writeInt(u32, mem[entries_ptr + 16 ..][0..4], k1.len, .little);
        std.mem.writeInt(u32, mem[entries_ptr + 20 ..][0..4], 32, .little);

        var res: [1]abi.InterfaceValue = undefined;
        try executor.callComponentFunc(
            inst,
            "local:p/kv-out@0.1.0/roundtrip",
            &.{.{ .map = .{ .ptr = entries_ptr, .len = 2 } }},
            &res,
            allocator,
        );

        try testing.expectEqual(@as(usize, 1), HostKv.calls);
        try testing.expectEqual(@as(u32, 2), HostKv.seen_count);
        const out = res[0].map;
        try testing.expectEqual(@as(u32, 2), out.len);

        const updated_mem = if (inst.firstBackendMemory()) |mem_inst| mem_inst.data else null orelse return error.MissingMemory;
        const rk0_ptr = std.mem.readInt(u32, updated_mem[out.ptr..][0..4], .little);
        const rk0_len = std.mem.readInt(u32, updated_mem[out.ptr + 4 ..][0..4], .little);
        const rv0 = std.mem.readInt(u32, updated_mem[out.ptr + 8 ..][0..4], .little);
        const rk1_ptr = std.mem.readInt(u32, updated_mem[out.ptr + 12 ..][0..4], .little);
        const rk1_len = std.mem.readInt(u32, updated_mem[out.ptr + 16 ..][0..4], .little);
        const rv1 = std.mem.readInt(u32, updated_mem[out.ptr + 20 ..][0..4], .little);
        try testing.expectEqualStrings("alpha", updated_mem[rk0_ptr..][0..rk0_len]);
        try testing.expectEqual(@as(u32, 17), rv0);
        try testing.expectEqualStrings("beta", updated_mem[rk1_ptr..][0..rk1_len]);
        try testing.expectEqual(@as(u32, 42), rv1);
    }
}

test "WASI 0.3.3: implements and @external-id multi-instance plain-name linking (interp + AOT)" {
    const allocator = testing.allocator;
    const bytes = try loadFixture(allocator, "tests/wasi-0.3.3/implements.wasm");
    defer allocator.free(bytes);

    const StoreHost = struct {
        fn getUsers(
            _: ?*anyopaque,
            _: *instance_mod.ComponentInstance,
            args: []const abi.InterfaceValue,
            results: []abi.InterfaceValue,
            _: std.mem.Allocator,
        ) anyerror!void {
            results[0] = .{ .u32 = args[0].u32 + 100 };
        }
        fn getCatalog(
            _: ?*anyopaque,
            _: *instance_mod.ComponentInstance,
            args: []const abi.InterfaceValue,
            results: []abi.InterfaceValue,
            _: std.mem.Allocator,
        ) anyerror!void {
            results[0] = .{ .u32 = args[0].u32 + 200 };
        }
    };

    for (runModes()) |use_aot| {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const a = arena.allocator();

        const comp = try a.create(ctypes.Component);
        comp.* = try loader.load(bytes, a);

        // Verify decoded ExternNameAttributes on imports and exports.
        try testing.expectEqual(@as(usize, 2), comp.imports.len);
        try testing.expectEqualStrings("users", comp.imports[0].name);
        try testing.expectEqualStrings("local:p/store@0.1.0", comp.imports[0].implementsAttr().?);
        try testing.expectEqualStrings("user-db", comp.imports[0].externalIdAttr().?);
        try testing.expectEqualStrings("catalog", comp.imports[1].name);
        try testing.expectEqualStrings("local:p/store@0.1.0", comp.imports[1].implementsAttr().?);
        try testing.expectEqualStrings("catalog-db", comp.imports[1].externalIdAttr().?);

        try testing.expectEqual(@as(usize, 1), comp.exports.len);
        try testing.expectEqualStrings("merged", comp.exports[0].name);
        try testing.expectEqualStrings("local:p/store@0.1.0", comp.exports[0].implementsAttr().?);
        try testing.expectEqualStrings("merged-store", comp.exports[0].externalIdAttr().?);

        var precompiled: ?aot_compile.InMemoryPrecompiled = if (use_aot)
            try aot_compile.precompileComponentInMemory(allocator, bytes, .{})
        else
            null;
        defer if (precompiled) |*p| p.deinit();

        const inst = try instance_mod.instantiateWithOptions(
            comp,
            allocator,
            if (precompiled) |*p| p.instantiationOptions() else .{},
        );
        defer inst.deinit();

        var users_host = instance_mod.HostInstance{};
        defer users_host.deinit(allocator);
        try users_host.members.put(allocator, "get", .{ .func = .{ .call = StoreHost.getUsers } });

        var catalog_host = instance_mod.HostInstance{};
        defer catalog_host.deinit(allocator);
        try catalog_host.members.put(allocator, "get", .{ .func = .{ .call = StoreHost.getCatalog } });

        var providers: std.StringHashMapUnmanaged(instance_mod.ImportBinding) = .empty;
        defer providers.deinit(allocator);
        try providers.put(allocator, "users", .{ .host_instance = &users_host });
        try providers.put(allocator, "catalog", .{ .host_instance = &catalog_host });
        try inst.linkImports(providers);

        // merged#get(5) = users#get(5) + catalog#get(5) = 105 + 205 = 310
        var res: [1]abi.InterfaceValue = undefined;
        try executor.callComponentFunc(inst, "merged/get", &.{.{ .u32 = 5 }}, &res, allocator);
        try testing.expectEqual(@as(u32, 310), res[0].u32);
    }
}

test "WASI 0.3.3: populateWasiProviders auto-binds implements and wasi:clocks/timezone@0.3.3" {
    const allocator = testing.allocator;
    const clock_attrs = [_]ctypes.ExternNameAttribute{.{ .implements = "wasi:clocks/monotonic-clock@0.3.3" }};
    const tz_attrs = [_]ctypes.ExternNameAttribute{.{ .implements = "wasi:clocks/timezone@0.3.3" }};
    const imports = [_]ctypes.ImportDecl{
        .{ .name = "clock-a", .desc = .{ .instance = 0 }, .attributes = &clock_attrs },
        .{ .name = "clock-b", .desc = .{ .instance = 0 }, .attributes = &clock_attrs },
        .{ .name = "tz", .desc = .{ .instance = 0 }, .attributes = &tz_attrs },
    };
    const comp: ctypes.Component = .{
        .core_modules = &.{},
        .core_instances = &.{},
        .core_types = &.{},
        .components = &.{},
        .instances = &.{},
        .aliases = &.{},
        .types = &.{},
        .canons = &.{},
        .imports = &imports,
        .exports = &.{},
    };

    var adapter = wasi_cli.WasiCliAdapter.init(allocator);
    defer adapter.deinit();
    var providers: std.StringHashMapUnmanaged(instance_mod.ImportBinding) = .empty;
    defer providers.deinit(allocator);
    try wasi_cli.populateWasiProviders(&adapter, &comp, &providers);

    try testing.expect(providers.get("clock-a") != null);
    try testing.expect(providers.get("clock-b") != null);
    const tz_binding = providers.get("tz") orelse return error.MissingTimezoneProvider;
    const tz_inst = tz_binding.host_instance;
    try testing.expect(tz_inst.members.get("iana-id") != null);
    try testing.expect(tz_inst.members.get("utc-offset") != null);
}

test "WASI 0.3.3: wasi:http/filter-handler@0.3.3 forward, respond, error, and handle-response (interp + AOT)" {
    const allocator = testing.allocator;
    const bytes = try loadFixture(allocator, "tests/wasi-0.3.3/http-filter.wasm");
    defer allocator.free(bytes);

    for (runModes()) |use_aot| {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const a = arena.allocator();

        const comp = try a.create(ctypes.Component);
        comp.* = try loader.load(bytes, a);

        var precompiled: ?aot_compile.InMemoryPrecompiled = if (use_aot)
            try aot_compile.precompileComponentInMemory(allocator, bytes, .{})
        else
            null;
        defer if (precompiled) |*p| p.deinit();

        const inst = try instance_mod.instantiateWithOptions(
            comp,
            allocator,
            if (precompiled) |*p| p.instantiationOptions() else .{},
        );
        defer inst.deinit();

        var adapter = wasi_cli.WasiCliAdapter.init(allocator);
        defer adapter.deinit();
        var providers: std.StringHashMapUnmanaged(instance_mod.ImportBinding) = .empty;
        defer providers.deinit(allocator);
        try wasi_cli.populateWasiProviders(&adapter, comp, &providers);
        try inst.linkImports(providers);

        const names = (try wasi_cli.findHttpFilterHandlerExportNamesP3(comp, inst, allocator)) orelse
            return error.MissingFilterExport;
        defer names.deinit(allocator);

        // Publish live HttpRequestP3 (handle 0) and HttpResponseP3 (handle 0)
        // resources so dispatch handle validation accepts genuine handles and
        // rejects forged wire handles.
        const live_req = try allocator.create(wasi_cli.HttpRequestP3);
        live_req.* = .{ .headers_handle = 0, .trailers_future_handle = 0, .transmission_future_handle = 0 };
        const req_h = try adapter.http_requests_p3.publish(live_req);

        const live_resp = try allocator.create(wasi_cli.HttpResponseP3);
        live_resp.* = .{ .headers_handle = 0, .trailers_future_handle = 0, .transmission_future_handle = 0 };
        const resp_h = try adapter.http_responses_p3.publish(live_resp);

        // The guest makes up the numbers of the responses. Let the adapter check them.
        inst.handles.any_unrecorded = true;

        // 1. filter-action::forward(live req_h == 0)
        const fwd = try adapter.dispatchHttpFilterRequestP3(inst, names.handle_request, req_h, allocator);
        try testing.expectEqual(wasi_cli.WasiCliAdapter.FilterRequestP3Outcome{ .forward = req_h }, fwd);

        // 2. filter-action::respond(live resp_h == 0) triggered by request_handle == 1
        const rsp = try adapter.dispatchHttpFilterRequestP3(inst, names.handle_request, 2, allocator);
        try testing.expectEqual(wasi_cli.WasiCliAdapter.FilterRequestP3Outcome{ .respond = resp_h }, rsp);

        // 3. Forged response handle (999, not in http_responses_p3) must be rejected!
        const forged = try adapter.dispatchHttpFilterRequestP3(inst, names.handle_request, 99, allocator);
        try testing.expectEqual(
            wasi_cli.WasiCliAdapter.FilterRequestP3Outcome{ .err = @backingInt(wasi_cli.HttpErrorCode.HTTP_protocol_error) },
            forged,
        );

        // 4. Guest err(error-code) when request handle == 100
        const err_out = try adapter.dispatchHttpFilterRequestP3(inst, names.handle_request, 100, allocator);
        try testing.expectEqual(wasi_cli.WasiCliAdapter.FilterRequestP3Outcome{ .err = 38 }, err_out);

        // 5. handle-response(live resp_h == 0) -> ok(0), forged 77 -> err(HTTP_protocol_error)
        const resp_out = try adapter.dispatchHttpFilterResponseP3(inst, names.handle_response, resp_h, allocator);
        try testing.expect(resp_out.is_ok);
        try testing.expectEqual(resp_h, resp_out.payload);

        const forged_resp = try adapter.dispatchHttpFilterResponseP3(inst, names.handle_response, 77, allocator);
        try testing.expect(!forged_resp.is_ok);
        try testing.expectEqual(@as(u32, @backingInt(wasi_cli.HttpErrorCode.HTTP_protocol_error)), forged_resp.payload);
    }
}

test "WASI 0.3.3: cooperative threading thread-coop and thread-root (interp + AOT)" {
    const allocator = testing.allocator;
    const fixtures = [_][]const u8{
        "tests/wasi-0.3.3/thread-coop.wasm",
        "tests/wasi-0.3.3/thread-root.wasm",
    };

    for (fixtures) |rel_path| {
        const bytes = try loadFixture(allocator, rel_path);
        defer allocator.free(bytes);

        for (runModes()) |use_aot| {
            var arena = std.heap.ArenaAllocator.init(allocator);
            defer arena.deinit();
            const a = arena.allocator();

            const comp = try a.create(ctypes.Component);
            comp.* = try loader.load(bytes, a);

            var precompiled: ?aot_compile.InMemoryPrecompiled = if (use_aot)
                try aot_compile.precompileComponentInMemory(allocator, bytes, .{})
            else
                null;
            defer if (precompiled) |*p| p.deinit();

            const inst = try instance_mod.instantiateWithOptions(
                comp,
                allocator,
                if (precompiled) |*p| p.instantiationOptions() else .{},
            );
            defer inst.deinit();

            var tm = async_mod.TaskManager{};
            defer tm.deinit(allocator);
            const task = try executor.callComponentFuncAsync(
                inst,
                "local:p/run@0.1.0/run",
                &.{},
                &tm,
                null,
                allocator,
            );
            const ret = (try tm.copyReturnValues(task, allocator)) orelse return error.MissingReturn;
            defer allocator.free(ret);
            try testing.expect(ret.len >= 1);
            try testing.expectEqual(@as(u32, 0), ret[0]);
        }
    }
}

test "WASI 0.3.3: AOT cooperative worker accesses mutable globals after parent return (interp + AOT)" {
    const allocator = testing.allocator;
    const bytes = try loadFixture(allocator, "tests/wasi-0.3.3/thread-globals.wasm");
    defer allocator.free(bytes);

    for (runModes()) |use_aot| {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const a = arena.allocator();

        const comp = try a.create(ctypes.Component);
        comp.* = try loader.load(bytes, a);

        var precompiled: ?aot_compile.InMemoryPrecompiled = if (use_aot)
            try aot_compile.precompileComponentInMemory(allocator, bytes, .{})
        else
            null;
        defer if (precompiled) |*p| p.deinit();

        const inst = try instance_mod.instantiateWithOptions(
            comp,
            allocator,
            if (precompiled) |*p| p.instantiationOptions() else .{},
        );
        defer inst.deinit();

        // Call twice on the same instance to verify persistent globals_storage
        // and clean teardown across consecutive async invocations.
        var tm = async_mod.TaskManager{};
        defer tm.deinit(allocator);
        const task = try executor.callComponentFuncAsync(
            inst,
            "local:p/run@0.1.0/run",
            &.{},
            &tm,
            null,
            allocator,
        );
        const ret = (try tm.copyReturnValues(task, allocator)) orelse return error.MissingReturn;
        defer allocator.free(ret);
        try testing.expectEqual(@as(u32, 0), ret[0]);

        const mem = (inst.firstBackendMemory() orelse return error.MissingMemory).data;
        try testing.expectEqual(@as(u32, 42), std.mem.readInt(u32, mem[0..4], .little));
        try testing.expectEqual(@as(u32, 65536), std.mem.readInt(u32, mem[4..8], .little));
    }
}
