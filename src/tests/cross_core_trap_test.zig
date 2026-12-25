//! A trap or a failed import that is reached through another core module or
//! component must end the call of every guest that waits for it, for the reason
//! of the innermost trap, and must leave no call state behind.

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");
const aot_harness = @import("aot_harness.zig");

const aot_compile = wamr.component_aot_compile;
const aot_runtime = wamr.aot_runtime;
const config = wamr.config;
const executor = wamr.component_executor;
const ComponentInstance = wamr.component_instance.ComponentInstance;
const InterfaceValue = wamr.canonical_abi.InterfaceValue;
const TrapReason = aot_runtime.TrapReason;

const cores_wasm = @embedFile("cross_core_trap_cores");
const components_wasm = @embedFile("cross_core_trap_components");

const Mode = struct { name: []const u8, options: aot_compile.PrecompileOptions };
const modes = [_]Mode{
    .{ .name = "aot", .options = .{} },
    .{ .name = "jit", .options = .{ .pass_preset = .fast } },
} ++ (if (builtin.cpu.arch == .x86_64) [_]Mode{
    .{ .name = "baseline", .options = .{ .jit_tier = .baseline } },
    .{ .name = "tiered", .options = .{ .jit_tier = .tiered, .tier1_threshold = 1 } },
    // Every loop moves into optimized code when it starts.
    .{ .name = "osr", .options = .{ .jit_tier = .tiered, .tier1_threshold = 1, .osr = .force } },
} else [_]Mode{}) ++
    // Like `wamr run`, which compiles components lazily on x86_64 only.
    (if (config.lazy_jit and builtin.cpu.arch == .x86_64) [_]Mode{
        .{ .name = "lazy", .options = .{ .pass_preset = .fast, .lazy_jit = true } },
    } else [_]Mode{});

const Fixture = struct {
    arena: *std.heap.ArenaAllocator,
    precompiled: ?aot_compile.InMemoryPrecompiled,
    inst: *ComponentInstance,

    /// Without `options`, every core module runs in the interpreter.
    fn init(bytes: []const u8, options: ?aot_compile.PrecompileOptions) !Fixture {
        var self = try load(bytes, options);
        errdefer self.deinit();
        try self.inst.linkImports(.empty);
        return self;
    }

    fn load(bytes: []const u8, options: ?aot_compile.PrecompileOptions) !Fixture {
        const gpa = std.testing.allocator;
        const arena = try gpa.create(std.heap.ArenaAllocator);
        errdefer gpa.destroy(arena);
        arena.* = .init(gpa);
        errdefer arena.deinit();
        var self = Fixture{
            .arena = arena,
            .precompiled = if (options) |o| try aot_compile.precompileComponentInMemory(gpa, bytes, o) else null,
            .inst = undefined,
        };
        errdefer if (self.precompiled) |*p| p.deinit();
        const component = try arena.allocator().create(wamr.component_types.Component);
        component.* = try wamr.component_loader.load(bytes, arena.allocator());
        var instantiation: wamr.component_core_backend.Options = .{};
        if (self.precompiled) |*p| {
            instantiation = p.instantiationOptions();
            instantiation.aot_only = true;
        }
        self.inst = try wamr.component_instance.instantiateWithOptions(component, gpa, instantiation);
        return self;
    }

    fn deinit(self: *Fixture) void {
        self.inst.deinit();
        if (self.precompiled) |*p| p.deinit();
        self.arena.deinit();
        std.testing.allocator.destroy(self.arena);
    }

    fn call(self: *Fixture, name: []const u8) !u32 {
        var buffer: [32]u8 = undefined;
        const path = if (self.inst.getExport(name) == null and std.mem.indexOfScalar(u8, name, '/') == null)
            try std.fmt.bufPrint(&buffer, "t:c/c/{s}", .{name})
        else
            name;
        var results: [1]InterfaceValue = undefined;
        try executor.callComponentFunc(self.inst, path, &.{}, &results, std.testing.allocator);
        return results[0].u32;
    }
};

/// The core instance that sets the global "after" when it continues.
fn caller(inst: *const ComponentInstance) *aot_runtime.AotInstance {
    const owner = if (inst.sub_instances.len > 0) inst.sub_instances[1].? else inst;
    return owner.core_instances[owner.core_instances.len - 1].aot_inst.?;
}

fn after(ai: *const aot_runtime.AotInstance) i32 {
    return ai.globals[ai.module.findExport("after", .global).?.index].value.i32;
}

fn expectNoActiveCall(inst: *const ComponentInstance) !void {
    for (inst.core_instances) |entry| if (entry.aot_inst) |ai| {
        try std.testing.expectEqual(0, ai.active_calls);
        try std.testing.expectEqual(@intFromPtr(&ai.thread_context), ai.vmctx.thread_context);
        try std.testing.expect(ai.thread_context.backend_context == null);
    };
    for (inst.sub_instances) |sub| if (sub) |child| {
        try std.testing.expect(child.may_leave);
        try expectNoActiveCall(child);
    };
    try std.testing.expect(wamr.execution_context.current() == null);
}

fn expectTrap(fixture: *Fixture, name: []const u8, reason: TrapReason) !void {
    try std.testing.expectError(error.TrapInCoreFunction, fixture.call(name));
    const ai = caller(fixture.inst);
    try std.testing.expectEqual(reason, aot_runtime.lastTrapReason(ai));
    try std.testing.expectEqual(0, after(ai));
    try expectNoActiveCall(fixture.inst);
    try std.testing.expectError(error.CannotEnterInstance, fixture.call("ok"));
}

const Case = struct { []const u8, TrapReason };

fn expectTraps(bytes: []const u8, cases: []const Case) !void {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    for (modes) |mode| {
        errdefer std.debug.print("mode {s}\n", .{mode.name});
        {
            var fixture = try Fixture.init(bytes, mode.options);
            defer fixture.deinit();
            for (0..3) |_| try std.testing.expectEqual(7, try fixture.call("ok"));
            try std.testing.expectEqual(1, after(caller(fixture.inst)));
            try expectNoActiveCall(fixture.inst);
        }
        for (cases) |case| {
            errdefer std.debug.print("export {s}\n", .{case[0]});
            var fixture = try Fixture.init(bytes, mode.options);
            defer fixture.deinit();
            try expectTrap(&fixture, case[0], case[1]);
            if (mode.options.osr == .force and std.mem.eql(u8, case[0], "loop")) {
                for (fixture.inst.core_instances[1..]) |entry| {
                    try std.testing.expectEqual(1, entry.aot_inst.?.tiering.osr.transfers.load(.monotonic));
                }
            }
        }
    }
}

test "a trap in a sibling core module ends the caller's call" {
    try expectTraps(cores_wasm, &.{
        .{ "unreachable", .unreachable_or_invalid_table_use },
        .{ "void", .unreachable_or_invalid_table_use },
        .{ "null", .unreachable_or_invalid_table_use },
        .{ "div", .integer_divide_by_zero },
        .{ "load", .out_of_bounds_memory },
        .{ "wide", .integer_divide_by_zero },
        .{ "nested", .integer_divide_by_zero },
        .{ "loop", .integer_divide_by_zero },
        .{ "table", .unreachable_or_invalid_table_use },
        .{ "ref", .unreachable_or_invalid_table_use },
        .{ "throw", .uncaught_exception },
    });
}

test "a sibling import that cannot be linked traps when it is called" {
    try expectTraps(cores_wasm, &.{
        .{ "pair", .unresolved_import },
        .{ "takes-ref", .unresolved_import },
    });
}

test "a trap in another component ends the caller's call" {
    try expectTraps(components_wasm, &.{
        .{ "div", .integer_divide_by_zero },
        .{ "post", .unreachable_or_invalid_table_use },
        // Raised in the caller's own realloc while the result is lowered.
        .{ "string", .unreachable_or_invalid_table_use },
        .{ "bad-string", .host_import_failed },
    });
}

test "fuel and cancellation in a sibling core module end the caller's call" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    for (modes) |mode| {
        errdefer std.debug.print("mode {s}\n", .{mode.name});
        {
            var options = mode.options;
            options.fuel_points = true;
            var fixture = try Fixture.init(cores_wasm, options);
            defer fixture.deinit();
            fixture.inst.prepareSandboxRun(1000);
            try expectTrap(&fixture, "spin", .fuel_exhausted);
        }
        var options = mode.options;
        options.cancel_points = true;
        var fixture = try Fixture.init(cores_wasm, options);
        defer fixture.deinit();
        fixture.inst.core_instances[1].aot_inst.?.requestCancel();
        try expectTrap(&fixture, "spin", .timed_out);
    }
}

test "a trapped core instance has consistent state" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    var fixture = try Fixture.init(cores_wasm, .{});
    defer fixture.deinit();
    try expectTrap(&fixture, "nested", .integer_divide_by_zero);
    for (fixture.inst.core_instances[1..]) |entry| {
        const ai = entry.aot_inst.?;
        var results: [1]aot_runtime.ScalarResult = undefined;
        const ok = aot_runtime.findExportFunc(ai, "ok").?;
        _ = try aot_runtime.callFuncScalar(ai, ok, &.{}, &.{.i32}, &.{}, &results);
        try std.testing.expectEqual(7, results[0].i32);
        try std.testing.expectEqual(TrapReason.unknown, aot_runtime.lastTrapReason(ai));
    }
}

test "the interpreter does not enter a trapped component again either" {
    if (comptime !config.interp) return error.SkipZigTest;
    for ([_]struct { []const u8, []const []const u8 }{
        .{ cores_wasm, &.{ "div", "nested", "loop", "table" } },
        .{ components_wasm, &.{ "div", "post", "string", "bad-string" } },
    }) |fixture_cases| {
        for (fixture_cases[1]) |name| {
            errdefer std.debug.print("export {s}\n", .{name});
            var fixture = try Fixture.init(fixture_cases[0], null);
            defer fixture.deinit();
            try std.testing.expectEqual(7, try fixture.call("ok"));
            try std.testing.expectError(error.TrapInCoreFunction, fixture.call(name));
            try std.testing.expectError(error.CannotEnterInstance, fixture.call("ok"));
        }
    }
}

/// How often guest code of the first core module ran.
fn entered(inst: *const ComponentInstance) i32 {
    const entry = inst.core_instances[0];
    if (entry.aot_inst) |ai| return ai.globals[ai.module.findExport("entered", .global).?.index].value.i32;
    const mi = entry.module_inst.?;
    return mi.globals[mi.module.findExport("entered", .global).?.index].value.i32;
}

fn expectNotEntered(fixture: *Fixture) !void {
    const before = entered(fixture.inst);
    try std.testing.expectError(error.CannotEnterInstance, fixture.call("ok"));
    try std.testing.expectEqual(null, fixture.inst.hostAllocGuest(8, 1));
    try std.testing.expectEqual(null, fixture.inst.hostAllocAndWrite("text", 1));
    try std.testing.expectEqual(before, entered(fixture.inst));
}

test "the host does not run guest code of a trapped component" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const Host = struct {
        /// Allocates in the guest once more after the guest's realloc trapped.
        fn strings(_: ?*anyopaque, inst: *ComponentInstance, _: []const InterfaceValue, _: []InterfaceValue, _: std.mem.Allocator) anyerror!void {
            for (0..3) |_| _ = inst.hostAllocAndWrite("text", 1);
            return error.OutOfMemory;
        }
    };
    var host: wamr.component_instance.HostInstance = .{};
    defer host.deinit(gpa);
    try host.members.put(gpa, "strings", .{ .func = .{ .call = &Host.strings } });
    var providers: std.StringHashMapUnmanaged(wamr.component_instance.ImportBinding) = .empty;
    defer providers.deinit(gpa);
    try providers.put(gpa, "t:h/h", .{ .host_instance = &host });

    for (modes ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        errdefer std.debug.print("mode {s}\n", .{if (mode) |m| m.name else "interpreter"});
        const options = if (mode) |m| m.options else null;
        for ([_][]const u8{ "trap", "strings", "bad-string" }) |name| {
            errdefer std.debug.print("export {s}\n", .{name});
            var fixture = try Fixture.load(@embedFile("cross_core_trap_reenter"), options);
            defer fixture.deinit();
            try fixture.inst.linkImports(providers);
            try std.testing.expectEqual(7, try fixture.call("ok"));
            try std.testing.expectEqual(64, fixture.inst.hostAllocAndWrite("text", 1).?);
            try std.testing.expectEqual(2, entered(fixture.inst));
            try std.testing.expect(std.meta.isError(fixture.call(name)));
            try std.testing.expectEqual(3, entered(fixture.inst));
            // The host function failed for another reason than the guest trapped.
            if (mode != null and std.mem.eql(u8, name, "strings"))
                try std.testing.expectEqual(.unreachable_or_invalid_table_use, aot_runtime.lastTrapReason(fixture.inst.core_instances[fixture.inst.core_instances.len - 1].aot_inst.?));
            try expectNotEntered(&fixture);
        }
        var fixture = try Fixture.load(@embedFile("cross_core_trap_start"), options);
        defer fixture.deinit();
        try std.testing.expectError(error.StartFunctionFailed, fixture.inst.linkImports(.empty));
        try expectNotEntered(&fixture);
    }
}

test "a component whose start function traps cannot be used" {
    if (comptime !config.interp) return error.SkipZigTest;
    var fixture = try Fixture.load(@embedFile("cross_core_trap_reenter"), null);
    defer fixture.deinit();
    const core = fixture.inst.core_instances[0].module_inst.?.module;
    const component: *wamr.component_types.Component = @constCast(fixture.inst.component);
    component.canons = &.{.{ .lift = .{ .core_func_idx = core.findExport("trap", .function).?.index, .type_idx = 0, .opts = &.{} } }};
    component.start = .{ .func_idx = 0, .args = &.{}, .results = 0 };
    try std.testing.expectError(error.StartFunctionFailed, fixture.inst.executeStart());
    try std.testing.expectEqual(1, entered(fixture.inst));
    try expectNotEntered(&fixture);
}

test "an async lift that fails between two callbacks counts as a trap" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    for (modes ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        errdefer std.debug.print("mode {s}\n", .{if (mode) |m| m.name else "interpreter"});
        for ([_][]const u8{ "returns", "code", "set", "wait", "time", "exit" }) |name| {
            errdefer std.debug.print("export {s}\n", .{name});
            var fixture = try Fixture.init(@embedFile("cross_core_trap_async"), if (mode) |m| m.options else null);
            defer fixture.deinit();
            var tasks: wamr.component_async.TaskManager = .{};
            defer tasks.deinit(gpa);
            if (std.mem.eql(u8, name, "time")) fixture.inst.requestSandboxCancel();
            const task = executor.callComponentFuncAsync(fixture.inst, if (std.mem.eql(u8, name, "time")) "wait" else name, &.{}, &tasks, null, gpa);
            if (std.mem.eql(u8, name, "returns")) {
                try std.testing.expectEqual(.returned, tasks.getState(try task).?);
                try std.testing.expectEqual(7, try fixture.call("ok"));
            } else {
                try std.testing.expect(std.meta.isError(task));
                try std.testing.expectError(error.CannotEnterInstance, fixture.call("ok"));
            }
        }
    }
}

test "the host can catch the exit of a component but not enter it again" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const adapter_mod = wamr.wasi_cli_adapter;
    for (modes ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        errdefer std.debug.print("mode {s}\n", .{if (mode) |m| m.name else "interpreter"});
        const options = if (mode) |m| m.options else null;
        for ([_][]const u8{ "exit", "async" }) |name| {
            errdefer std.debug.print("export {s}\n", .{name});
            var adapter = adapter_mod.WasiCliAdapter.init(gpa);
            defer adapter.deinit();
            var fixture = try Fixture.load(@embedFile("cross_core_trap_exit"), options);
            defer fixture.deinit();
            var providers: std.StringHashMapUnmanaged(wamr.component_instance.ImportBinding) = .empty;
            defer providers.deinit(gpa);
            try adapter_mod.populateWasiProviders(&adapter, fixture.inst.component, &providers);
            try fixture.inst.linkImports(providers);
            try std.testing.expectEqual(7, try fixture.call("ok"));
            var tasks: wamr.component_async.TaskManager = .{};
            defer tasks.deinit(gpa);
            try std.testing.expectError(error.WasiExit, if (std.mem.eql(u8, name, "async"))
                executor.callComponentFuncAsync(fixture.inst, name, &.{}, &tasks, null, gpa)
            else
                fixture.call(name));
            try std.testing.expectEqual(1, adapter.exit_code);
            // Guest code runs neither after the exit nor in a second call.
            try std.testing.expectEqual(2, entered(fixture.inst));
            try expectNotEntered(&fixture);
        }
        for ([_][]const u8{ @embedFile("cross_core_trap_run-exit"), @embedFile("cross_core_trap_start-exit") }, [_]u32{ 7, 1 }) |bytes, code| {
            var adapter = adapter_mod.WasiCliAdapter.init(gpa);
            defer adapter.deinit();
            var fixture = try Fixture.load(bytes, options);
            defer fixture.deinit();
            const instantiation: wamr.component_core_backend.Options = if (fixture.precompiled) |*p| p.instantiationOptions() else .{};
            const outcome = try adapter_mod.runLoadedComponent(fixture.inst.component, gpa, &adapter, instantiation);
            try std.testing.expectEqual(code, outcome.exit_code);
        }
    }
}

test "a component cannot pass on an invalid value" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const Host = struct {
        fn accept(_: ?*anyopaque, _: *ComponentInstance, _: []const InterfaceValue, results: []InterfaceValue, _: std.mem.Allocator) anyerror!void {
            results[0] = .{ .u32 = 0 };
        }
    };
    var host: wamr.component_instance.HostInstance = .{};
    defer host.deinit(gpa);
    for ([_][]const u8{ "char", "string", "chars", "nest", "async-nest", "wide", "sum" }) |name|
        try host.members.put(gpa, name, .{ .func = .{ .call = &Host.accept } });
    var providers: std.StringHashMapUnmanaged(wamr.component_instance.ImportBinding) = .empty;
    defer providers.deinit(gpa);
    try providers.put(gpa, "t:h/h", .{ .host_instance = &host });

    for (modes ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        errdefer std.debug.print("mode {s}\n", .{if (mode) |m| m.name else "interpreter"});
        const options = if (mode) |m| m.options else null;
        var fixture = try Fixture.load(@embedFile("cross_core_trap_values"), options);
        defer fixture.deinit();
        try fixture.inst.linkImports(providers);
        for ([_][]const u8{ "t:c/host", "t:c/component" }) |callee| {
            var lines = std.mem.tokenizeAny(u8, @embedFile("cross_core_trap_values_table"), "\r\n");
            while (lines.next()) |line| {
                if (line[0] == '#') continue;
                errdefer std.debug.print("{s}: {s}\n", .{ callee, line });
                var words = std.mem.tokenizeScalar(u8, line, ' ');
                var path: [32]u8 = undefined;
                const name = try std.fmt.bufPrint(&path, "{s}/{s}", .{ callee, words.next().? });
                const valid = std.mem.eql(u8, words.next().?, "ok");
                var args: [7]InterfaceValue = undefined;
                var count: usize = 0;
                while (words.next()) |word| : (count += 1) {
                    const number = try std.fmt.parseInt(u64, word, 0);
                    args[count] = if (std.mem.endsWith(u8, name, "/r-long")) .{ .u64 = number } else .{ .u32 = @intCast(number) };
                }
                var results: [1]InterfaceValue = undefined;
                if (std.mem.indexOf(u8, name, "/t-") != null) {
                    var tasks: wamr.component_async.TaskManager = .{};
                    defer tasks.deinit(gpa);
                    const task = executor.callComponentFuncAsync(fixture.inst, name, args[0..count], &tasks, null, gpa);
                    if (valid) _ = try task else try std.testing.expect(std.meta.isError(task));
                } else if (executor.callComponentFunc(fixture.inst, name, args[0..count], &results, gpa)) {
                    defer results[0].deinit(gpa);
                    try std.testing.expect(valid);
                    // No bit is lost, and none that is not part of the value gets out.
                    if (std.mem.endsWith(u8, name, "/r-long")) try std.testing.expectEqual(args[0].u64, results[0].tuple_val[0].u64);
                    if (std.mem.endsWith(u8, name, "/r-bits")) try std.testing.expectEqual(7, results[0].flags_val[0]);
                    if (std.mem.eql(u8, name, "t:c/component/a-sum")) try std.testing.expectEqual(18, results[0].u32);
                    if (std.mem.eql(u8, name, "t:c/component/a-wide")) try std.testing.expectEqual(args[3].u32, results[0].u32);
                } else |err| if (valid) return err;
                try std.testing.expectEqual(!valid, fixture.inst.hasTrapped());
                if (!valid) {
                    const fresh = try Fixture.load(@embedFile("cross_core_trap_values"), options);
                    fixture.deinit();
                    fixture = fresh;
                    try fixture.inst.linkImports(providers);
                }
            }
        }
    }
}

/// The functions of $h in strings.wat, which do the same as those of $K.
const StringHost = struct {
    const WitString = wamr.component_canon_comptime.WitString;
    const PtrLen = InterfaceValue.PtrLen;

    fn digest(start: u64, text: []const u8) u64 {
        var sum = (start ^ text.len) *% 0x100000001b3;
        for (text) |byte| sum = (sum ^ byte) *% 0x100000001b3;
        return sum;
    }
    fn see(_: *ComponentInstance, text: WitString) u64 {
        return digest(1, text.slice());
    }
    fn echo(_: ?*anyopaque, inst: *ComponentInstance, args: []const InterfaceValue, results: []InterfaceValue, _: std.mem.Allocator) anyerror!void {
        results[0] = .{ .string = try copied(inst, inst.readGuestBytes(args[0].string.ptr, args[0].string.len).?) };
    }
    fn copied(inst: *ComponentInstance, text: []const u8) !PtrLen {
        const gpa = std.testing.allocator;
        // The allocation can move the memory with the text.
        const bytes = try gpa.dupe(u8, text);
        defer gpa.free(bytes);
        return .{ .ptr = inst.hostAllocAndWrite(bytes, 1).?, .len = @intCast(bytes.len) };
    }
    fn many(_: ?*anyopaque, inst: *ComponentInstance, args: []const InterfaceValue, results: []InterfaceValue, _: std.mem.Allocator) anyerror!void {
        var sum: u64 = 0;
        for (args) |arg| sum = digest(sum, inst.readGuestBytes(arg.string.ptr, arg.string.len).?);
        results[0] = .{ .u64 = sum };
    }
    fn nest(_: ?*anyopaque, inst: *ComponentInstance, args: []const InterfaceValue, results: []InterfaceValue, allocator: std.mem.Allocator) anyerror!void {
        const items = args[0].list;
        var sum: u64 = 0;
        const list = inst.hostAllocGuest(items.len * 8, 4).?;
        for (0..items.len) |i| {
            const item = inst.readGuestBytes(@intCast(items.ptr + i * 24), 24).?[0..24].*;
            const words: [6]u32 = @bitCast(item);
            sum = digest(sum, inst.readGuestBytes(words[1], words[2]).?) + item[0];
            if (item[12] != 0) sum = digest(sum, inst.readGuestBytes(words[4], words[5]).?);
            @memcpy(inst.writableGuestBytes(@intCast(list + i * 8), 8).?, item[4..12]);
        }
        const strings = try allocator.create(InterfaceValue);
        strings.* = .{ .list = .{ .ptr = list, .len = items.len } };
        const fields = try allocator.dupe(InterfaceValue, &.{ .{ .u64 = sum }, .{ .result_val = .{ .is_ok = true, .payload = strings } } });
        results[0] = .{ .tuple_val = fields };
    }
    fn provide(host: *wamr.component_instance.HostInstance, gpa: std.mem.Allocator) !void {
        try host.members.put(gpa, "see", .{ .func = wamr.component_canon_comptime.makeHostFunc(see) });
        inline for (.{ "echo", "many", "nest" }) |name| try host.members.put(gpa, name, .{ .func = .{ .call = &@field(StringHost, name) } });
    }
};

test "both sides of a call choose where strings go and their encoding" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var host: wamr.component_instance.HostInstance = .{};
    defer host.deinit(gpa);
    try StringHost.provide(&host, gpa);
    var providers: std.StringHashMapUnmanaged(wamr.component_instance.ImportBinding) = .empty;
    defer providers.deinit(gpa);
    try providers.put(gpa, "h", .{ .host_instance = &host });
    for (modes ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        errdefer std.debug.print("mode {s}\n", .{if (mode) |m| m.name else "interpreter"});
        var fixture = try Fixture.load(@embedFile("cross_core_trap_strings"), if (mode) |m| m.options else null);
        defer fixture.deinit();
        try fixture.inst.linkImports(providers);
        var failed = false;
        var lines = std.mem.tokenizeAny(u8, @embedFile("cross_core_trap_strings_table"), "\r\n");
        while (lines.next()) |line| {
            if (line[0] == '#') continue;
            var words = std.mem.tokenizeScalar(u8, line, ' ');
            var path: [32]u8 = undefined;
            const name = try std.fmt.bufPrint(&path, "t:c/component/{s}", .{words.next().?});
            const from = try std.fmt.parseInt(u32, words.next().?, 10);
            const to = try std.fmt.parseInt(u32, words.next().?, 10);
            const args: usize = if (std.mem.endsWith(u8, name, "e") or std.mem.endsWith(u8, name, "o")) 3 else 2;
            var text: u32 = 0;
            while (words.next()) |word| : (text += 1) {
                // What a host function gets and returns is the same as for a component with UTF-8.
                for ([_]u32{ to, 3 }) |callee| {
                    if (callee == 3 and to != 0) continue;
                    var results: [1]InterfaceValue = undefined;
                    errdefer std.debug.print("{s} {} {} {}\n", .{ name, from, callee, text });
                    try executor.callComponentFunc(fixture.inst, name, ([_]InterfaceValue{ .{ .u32 = from }, .{ .u32 = callee }, .{ .u32 = text } })[0..args], &results, gpa);
                    if (results[0].u64 == try std.fmt.parseInt(u64, word, 0)) continue;
                    std.debug.print("{s} {} {} {}: got 0x{x:0>16}, not {s}\n", .{ name, from, callee, text, results[0].u64, word });
                    failed = true;
                }
            }
        }
        try std.testing.expect(!failed);
    }
}

test "calls leave nothing behind in the memory of `wamr run`" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var host: wamr.component_instance.HostInstance = .{};
    defer host.deinit(gpa);
    try StringHost.provide(&host, gpa);
    var providers: std.StringHashMapUnmanaged(wamr.component_instance.ImportBinding) = .empty;
    defer providers.deinit(gpa);
    try providers.put(gpa, "h", .{ .host_instance = &host });
    for ([_]?Mode{ modes[0], modes[1] } ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        errdefer std.debug.print("mode {s}\n", .{if (mode) |m| m.name else "interpreter"});
        // The component and its instance live in it, as in `wamr run`.
        const memory = try wamr.component_instance_memory.Memory.create(gpa);
        defer memory.destroy();
        const allocator = memory.allocator();
        var instances: [2]*ComponentInstance = undefined;
        var compiled: [2]?aot_compile.InMemoryPrecompiled = .{ null, null };
        defer for (&compiled) |*code| if (code.*) |*c| c.deinit();
        for ([_][]const u8{ @embedFile("cross_core_trap_strings"), @embedFile("cross_core_trap_memory") }, &instances, &compiled) |bytes, *inst, *code| {
            if (mode) |m| code.* = try aot_compile.precompileComponentInMemory(gpa, bytes, m.options);
            const component = try allocator.create(wamr.component_types.Component);
            component.* = try wamr.component_loader.load(bytes, allocator);
            var instantiation: wamr.component_core_backend.Options = .{};
            if (code.*) |*c| {
                instantiation = c.instantiationOptions();
                instantiation.aot_only = true;
            }
            inst.* = try wamr.component_instance.instantiateWithOptions(component, allocator, instantiation);
            try inst.*.linkImports(providers);
        }
        defer for (instances) |inst| inst.deinit();
        var warm: usize = 0;
        for (0..30) |round| {
            if (round == 10) warm = memory.held();
            // Every function of strings.wat from every encoding to every other and to the
            // host: strings, lists of them, and tuples and results with strings, also
            // from a host function that allocates a payload before its parent.
            var lines = std.mem.tokenizeAny(u8, @embedFile("cross_core_trap_strings_table"), "\r\n");
            while (lines.next()) |line| {
                if (line[0] == '#') continue;
                var words = std.mem.tokenizeScalar(u8, line, ' ');
                var path: [32]u8 = undefined;
                const name = try std.fmt.bufPrint(&path, "t:c/component/{s}", .{words.next().?});
                const from = try std.fmt.parseInt(u32, words.next().?, 10);
                const to = try std.fmt.parseInt(u32, words.next().?, 10);
                const args: usize = if (std.mem.endsWith(u8, name, "e") or std.mem.endsWith(u8, name, "o")) 3 else 2;
                var text: u32 = 0;
                while (words.next()) |_| : (text += 1) for ([_]u32{ to, 3 }) |callee| {
                    if (callee == 3 and to != 0) continue;
                    var results: [1]InterfaceValue = undefined;
                    try executor.callComponentFunc(instances[0], name, ([_]InterfaceValue{ .{ .u32 = from }, .{ .u32 = callee }, .{ .u32 = text } })[0..args], &results, allocator);
                };
            }
            // Texts below and above the buffer on the stack and the largest bucket, to the
            // host, to a component that returns them in a tuple, and with a handle.
            for ([_]u32{ 100, 3000, 20000 }) |units| for (0..3) |callee| {
                var results: [1]InterfaceValue = undefined;
                try executor.callComponentFunc(instances[1], "t:c/c/run", &.{ .{ .u32 = units }, .{ .u32 = @intCast(callee) } }, &results, allocator);
                try std.testing.expectEqual(units, results[0].u32);
            };
        }
        // Not even one more chunk of buckets. In an arena, each call of a host function
        // from a UTF-16 component kept the memory of its text, and each call with handles
        // or with a host result that has a payload kept some too.
        const grown = memory.held() -| warm;
        errdefer std.debug.print("grew by {d} bytes\n", .{grown});
        try std.testing.expect(grown < 256 * 1024);
    }
}

/// Passes allocations on to `child` and knows which it made. A free of memory that it did
/// not allocate is counted instead.
const Owned = struct {
    child: std.mem.Allocator,
    mutex: std.Io.Mutex = .init,
    live: std.AutoHashMapUnmanaged(usize, void) = .empty,
    foreign: usize = 0,

    fn allocator(self: *Owned) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn deinit(self: *Owned) void {
        self.live.deinit(std.testing.allocator);
    }

    fn owns(self: *Owned, memory: []u8) bool {
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        return self.live.contains(@intFromPtr(memory.ptr));
    }

    fn alloc(context: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *Owned = @ptrCast(@alignCast(context));
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        self.live.ensureUnusedCapacity(std.testing.allocator, 1) catch return null;
        const ptr = self.child.rawAlloc(len, alignment, ret_addr) orelse return null;
        self.live.putAssumeCapacity(@intFromPtr(ptr), {});
        return ptr;
    }

    fn resize(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *Owned = @ptrCast(@alignCast(context));
        return self.owns(memory) and self.child.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remap(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *Owned = @ptrCast(@alignCast(context));
        if (!self.owns(memory)) return null;
        const ptr = self.child.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        _ = self.live.remove(@intFromPtr(memory.ptr));
        self.live.putAssumeCapacity(@intFromPtr(ptr), {});
        return ptr;
    }

    fn free(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *Owned = @ptrCast(@alignCast(context));
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        if (self.live.remove(@intFromPtr(memory.ptr))) return self.child.rawFree(memory, alignment, ret_addr);
        self.foreign += 1;
    }
};

test "the host and the instance free only their own memory" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const bytes = @embedFile("cross_core_trap_stdio");
    for ([_]?Mode{ modes[0], modes[1] } ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        errdefer std.debug.print("mode {s}\n", .{if (mode) |m| m.name else "interpreter"});
        // As in `wamr run`: the instance has its own memory, and the adapter has the
        // allocator of the program.
        const memory = try wamr.component_instance_memory.Memory.create(gpa);
        defer memory.destroy();
        var instance: Owned = .{ .child = memory.allocator() };
        defer instance.deinit();
        var host: Owned = .{ .child = gpa };
        defer host.deinit();
        var adapter = wamr.wasi_cli_adapter.WasiCliAdapter.init(host.allocator());
        defer adapter.deinit();
        adapter.setStdinBytes("input");
        var code = if (mode) |m| try aot_compile.precompileComponentInMemory(gpa, bytes, m.options) else null;
        defer if (code) |*c| c.deinit();
        const component = try instance.allocator().create(wamr.component_types.Component);
        component.* = try wamr.component_loader.load(bytes, instance.allocator());
        var instantiation: wamr.component_core_backend.Options = .{};
        if (code) |*c| {
            instantiation = c.instantiationOptions();
            instantiation.aot_only = true;
        }
        const outcome = try wamr.wasi_cli_adapter.runLoadedComponentP3(component, instance.allocator(), &adapter, instantiation);
        try std.testing.expect(outcome.is_ok);
        try std.testing.expectEqualStrings("early late\n", adapter.getStdoutBytes());
        try std.testing.expectEqualStrings("early late\n", adapter.getStderrBytes());
        try std.testing.expectEqual(0, host.foreign);
        try std.testing.expectEqual(0, instance.foreign);
    }
}

/// The functions of $K in numbers.wat.
const NumberHost = struct {
    fn mix(_: ?*anyopaque, _: *ComponentInstance, args: []const InterfaceValue, results: []InterfaceValue, _: std.mem.Allocator) anyerror!void {
        const t = args[1].tuple_val;
        const c: f32 = @bitCast(t[2].f32);
        const o: f64 = if (args[2].option_val.payload) |p| @bitCast(p.f64) else 0;
        const v = args[3].variant_val;
        const bits: u64 = switch (v.payload.?.*) {
            .u32 => |x| x,
            .f64 => |x| x,
            .s64 => |x| @bitCast(x),
            .f32 => |x| x,
            else => return error.InvalidArgs,
        };
        var sum = args[0].u64 +% t[0].u64 *% 3 +% bits *% 19;
        sum +%= @bitCast(@as(i64, t[1].s8) * 5 + @as(i64, @trunc(c)) * 7);
        sum +%= @bitCast(@as(i64, @intFromBool(args[2].option_val.is_some)) * 11 + @as(i64, @trunc(o)) * 13 + @as(i64, v.discriminant) * 17);
        results[0] = .{ .u64 = sum };
    }
    fn narrow(_: ?*anyopaque, _: *ComponentInstance, args: []const InterfaceValue, results: []InterfaceValue, _: std.mem.Allocator) anyerror!void {
        const t = args[1].tuple_val;
        const o: i32 = args[2].option_val.payload.?.s16;
        results[0] = .{ .s16 = @intCast(args[0].s8 + @as(i32, t[0].s16) * 3 + @as(i32, t[1].s8) * 5 + 7 + o * 11) };
    }
    fn long(_: ?*anyopaque, _: *ComponentInstance, args: []const InterfaceValue, results: []InterfaceValue, _: std.mem.Allocator) anyerror!void {
        results[0] = .{ .s64 = args[0].s64 + 1 };
    }
    fn double(_: ?*anyopaque, _: *ComponentInstance, args: []const InterfaceValue, results: []InterfaceValue, _: std.mem.Allocator) anyerror!void {
        results[0] = .{ .f64 = @bitCast(@as(f64, @bitCast(args[0].f64)) * 2) };
    }
    fn single(_: ?*anyopaque, _: *ComponentInstance, args: []const InterfaceValue, results: []InterfaceValue, _: std.mem.Allocator) anyerror!void {
        results[0] = .{ .f32 = @bitCast(@as(f32, @bitCast(args[0].f32)) * 2) };
    }
    fn boxed(context: ?*anyopaque, inst: *ComponentInstance, args: []const InterfaceValue, results: []InterfaceValue, gpa: std.mem.Allocator) anyerror!void {
        const field = try gpa.alloc(InterfaceValue, 1);
        try double(context, inst, args, field, gpa);
        results[0] = .{ .tuple_val = field };
    }
};

test "numbers of every width keep their value" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var host: wamr.component_instance.HostInstance = .{};
    defer host.deinit(gpa);
    inline for ([_][]const u8{ "mix", "narrow", "long", "double", "single", "boxed" }) |name|
        try host.members.put(gpa, name, .{ .func = .{ .call = &@field(NumberHost, name) } });
    var providers: std.StringHashMapUnmanaged(wamr.component_instance.ImportBinding) = .empty;
    defer providers.deinit(gpa);
    try providers.put(gpa, "t:h/n", .{ .host_instance = &host });

    const long: u64 = 0x1234_5678_9abc_def0;
    const minus_seven: u64 = @bitCast(@as(i64, -7));
    // The results of wasmtime 51.
    const expected = [_]struct { []const u8, []const u64 }{
        .{ "mix-word", &.{0x5000000100000050} },
        .{ "mix-double", &.{0x11db000100000025} },
        .{ "mix-long", &.{0x50000000ffffff7b} },
        .{ "mix-single", &.{0x5000000f51d00011} },
        .{ "narrow", &.{0xffffffffffffec6f} },
        .{ "long", &.{long + 1} },
        .{ "double", &.{@as(u64, @bitCast(@as(f64, 2.5)))} },
        .{ "single", &.{@as(u32, @bitCast(@as(f32, 2.5)))} },
        .{ "boxed", &.{@as(u64, @bitCast(@as(f64, 2.5)))} },
        .{ "return-long", &.{long} },
        .{ "return-mix", &.{ long, 0xffff_fffe, @bitCast(@as(f64, -2.5)), @as(u32, @bitCast(@as(f32, 1.25))) } },
        .{ "return-variant", &.{ 2, minus_seven } },
    };
    var wrong: usize = 0;
    for (modes ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        const mode_name = if (mode) |m| m.name else "interpreter";
        const options = if (mode) |m| m.options else null;
        var fixture = try Fixture.load(@embedFile("cross_core_trap_numbers"), options);
        defer fixture.deinit();
        try fixture.inst.linkImports(providers);
        for ([_][]const u8{ "t:c/host", "t:c/component" }) |provider| for (expected) |case| {
            var path: [32]u8 = undefined;
            const name = try std.fmt.bufPrint(&path, "{s}/{s}", .{ provider, case[0] });
            // Both ways to call an export: with values, and as a task that keeps the core values.
            var tasks: wamr.component_async.TaskManager = .{};
            defer tasks.deinit(gpa);
            const task = executor.callComponentFuncAsync(fixture.inst, name, &.{}, &tasks, null, gpa) catch |err| {
                std.debug.print("mode {s}, {s}: {s}\n", .{ mode_name, name, @errorName(err) });
                wrong += 1;
                const fresh = try Fixture.load(@embedFile("cross_core_trap_numbers"), options);
                fixture.deinit();
                fixture = fresh;
                try fixture.inst.linkImports(providers);
                continue;
            };
            const lanes = (try tasks.copyReturnValues(task, gpa)).?;
            defer gpa.free(lanes);
            if (std.mem.eql(u64, case[1], lanes)) continue;
            std.debug.print("mode {s}, {s}: {any} instead of {any}\n", .{ mode_name, name, lanes, case[1] });
            wrong += 1;
        };

        // The arguments of "mix long", from the host.
        const payload: InterfaceValue = .{ .s64 = -7 };
        const some: InterfaceValue = .{ .f64 = @bitCast(@as(f64, -5.5)) };
        for ([_][]const u8{ "t:c/host/mix", "t:c/component/mix" }) |name| {
            var results: [1]InterfaceValue = undefined;
            executor.callComponentFunc(fixture.inst, name, &.{
                .{ .u64 = 0x100000001 },
                .{ .tuple_val = &.{ .{ .u64 = 0x7000000000000002 }, .{ .s8 = -3 }, .{ .f32 = @bitCast(@as(f32, 4.5)) } } },
                .{ .option_val = .{ .is_some = true, .payload = &some } },
                .{ .variant_val = .{ .discriminant = 2, .payload = &payload } },
            }, &results, gpa) catch |err| {
                std.debug.print("mode {s}, {s}: {s}\n", .{ mode_name, name, @errorName(err) });
                wrong += 1;
                continue;
            };
            if (results[0].u64 == 0x50000000ffffff7b) continue;
            std.debug.print("mode {s}, {s}: {x} instead of 0x50000000ffffff7b\n", .{ mode_name, name, results[0].u64 });
            wrong += 1;
        }
    }
    try std.testing.expectEqual(0, wrong);
}

/// Functions of the host in numbers.wat whose results have another kind than their type.
const WrongNumberHost = struct {
    fn mix(_: ?*anyopaque, _: *ComponentInstance, _: []const InterfaceValue, results: []InterfaceValue, _: std.mem.Allocator) anyerror!void {
        results[0] = .{ .u32 = 1 };
    }
    fn boxed(_: ?*anyopaque, _: *ComponentInstance, _: []const InterfaceValue, results: []InterfaceValue, gpa: std.mem.Allocator) anyerror!void {
        const field = try gpa.alloc(InterfaceValue, 1);
        field[0] = .{ .f32 = 0 };
        results[0] = .{ .tuple_val = field };
    }
};

test "a host function whose result has another kind than its type traps" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var host: wamr.component_instance.HostInstance = .{};
    defer host.deinit(gpa);
    inline for ([_][]const u8{ "narrow", "long", "double", "single" }) |name|
        try host.members.put(gpa, name, .{ .func = .{ .call = &@field(NumberHost, name) } });
    inline for ([_][]const u8{ "mix", "boxed" }) |name|
        try host.members.put(gpa, name, .{ .func = .{ .call = &@field(WrongNumberHost, name) } });
    var providers: std.StringHashMapUnmanaged(wamr.component_instance.ImportBinding) = .empty;
    defer providers.deinit(gpa);
    try providers.put(gpa, "t:h/n", .{ .host_instance = &host });

    for (modes ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        errdefer std.debug.print("mode {s}\n", .{if (mode) |m| m.name else "interpreter"});
        const options = if (mode) |m| m.options else null;
        // A `u32` for a `u64`, and an `f32` in a `tuple<f64>`.
        for ([_][]const u8{ "t:c/host/mix-word", "t:c/host/boxed" }) |name| {
            errdefer std.debug.print("{s}\n", .{name});
            var fixture = try Fixture.load(@embedFile("cross_core_trap_numbers"), options);
            defer fixture.deinit();
            try fixture.inst.linkImports(providers);
            var results: [1]InterfaceValue = undefined;
            if (executor.callComponentFunc(fixture.inst, name, &.{}, &results, gpa)) |_| {
                results[0].deinit(gpa);
                return error.TestUnexpectedResult;
            } else |_| {}
            try std.testing.expect(fixture.inst.hasTrapped());
        }
    }
}

/// Makes and uses the resources of "t:h/r". The number of a resource is a counter.
const ResourceHost = struct {
    numbers: std.ArrayListUnmanaged(u32) = .empty,

    fn make(self: *ResourceHost, n: u32) !InterfaceValue {
        try self.numbers.append(std.testing.allocator, n);
        return .{ .handle = @intCast(self.numbers.items.len - 1) };
    }

    /// The sum of the resources in a value.
    fn sum(self: *ResourceHost, inst: *ComponentInstance, value: InterfaceValue) u32 {
        var total: u32 = 0;
        switch (value) {
            .handle => |number| total = self.numbers.items[number],
            .record_val => |fields| for (fields) |field| {
                // The only list of a record has variants.
                total += if (field == .list) self.items(inst, field.list) else self.sum(inst, field);
            },
            .option_val => |option| if (option.payload) |payload| {
                total = self.sum(inst, payload.*);
            },
            .result_val => |result| total = self.sum(inst, result.payload.?.*),
            .list => |list| for (0..list.len) |i| {
                total += self.numbers.items[word(inst, @intCast(list.ptr + 4 * i)) - 1];
            },
            else => {},
        }
        return total;
    }

    fn items(self: *ResourceHost, inst: *ComponentInstance, list: InterfaceValue.PtrLen) u32 {
        var total: u32 = 0;
        for (0..list.len) |i| {
            const at: u32 = @intCast(list.ptr + 12 * i);
            switch (word(inst, at) & 0xff) {
                1 => total += self.numbers.items[word(inst, at + 4) - 1],
                2 => total += self.sum(inst, .{ .list = .{ .ptr = word(inst, at + 4), .len = word(inst, at + 8) } }),
                else => {},
            }
        }
        return total;
    }

    fn word(inst: *ComponentInstance, at: u32) u32 {
        return std.mem.readInt(u32, inst.readGuestBytes(at, 4).?[0..4], .little);
    }

    fn Function(comptime name: []const u8) type {
        return struct {
            fn call(context: ?*anyopaque, inst: *ComponentInstance, args: []const InterfaceValue, results: []InterfaceValue, gpa: std.mem.Allocator) anyerror!void {
                const self: *ResourceHost = @ptrCast(@alignCast(context.?));
                const eql = std.mem.eql;
                results[0] = if (comptime eql(u8, name, "make") or eql(u8, name, "make-s"))
                    try self.make(args[0].u32)
                else if (comptime eql(u8, name, "make-all")) blk: {
                    var numbers: [8]u32 = undefined;
                    for (numbers[0..args[0].u32], 1..) |*number, i| number.* = 1 + (try self.make(@intCast(10 * i))).handle;
                    const bytes = std.mem.sliceAsBytes(numbers[0..args[0].u32]);
                    const at = inst.hostAllocGuest(@intCast(bytes.len), 4).?;
                    @memcpy(inst.writableGuestBytes(at, @intCast(bytes.len)).?, bytes);
                    break :blk .{ .list = .{ .ptr = at, .len = args[0].u32 } };
                } else if (comptime eql(u8, name, "make-pair")) blk: {
                    const pair = try gpa.alloc(InterfaceValue, 2);
                    pair[0] = try self.make(args[0].u32);
                    pair[1] = try self.make(args[0].u32 + 1);
                    break :blk .{ .tuple_val = pair };
                } else if (comptime eql(u8, name, "make-maybe")) blk: {
                    const payload = try gpa.create(InterfaceValue);
                    if (args[0].u32 == 2) {
                        payload.* = try self.make(7);
                        break :blk .{ .result_val = .{ .is_ok = false, .payload = payload } };
                    }
                    payload.* = .{ .option_val = .{ .is_some = args[0].u32 == 0, .payload = null } };
                    if (args[0].u32 == 0) {
                        const some = try gpa.create(InterfaceValue);
                        some.* = try self.make(8);
                        payload.option_val.payload = some;
                    }
                    break :blk .{ .result_val = .{ .is_ok = true, .payload = payload } };
                } else blk: {
                    var total: u32 = 0;
                    for (args) |arg| total += self.sum(inst, arg);
                    break :blk .{ .u32 = total };
                };
            }
        };
    }
};

test "a component can only pass on the handles that it has" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var resources: ResourceHost = .{};
    defer resources.numbers.deinit(gpa);
    var host: wamr.component_instance.HostInstance = .{};
    defer host.deinit(gpa);
    inline for ([_][]const u8{ "make", "make-s", "get", "take", "both", "sum", "take-all", "nest", "wide", "make-all", "make-pair", "make-maybe" }) |name|
        try host.members.put(gpa, name, .{ .func = .{ .context = &resources, .call = &ResourceHost.Function(name).call } });
    var providers: std.StringHashMapUnmanaged(wamr.component_instance.ImportBinding) = .empty;
    defer providers.deinit(gpa);
    try providers.put(gpa, "t:h/r", .{ .host_instance = &host });

    var wrong: usize = 0;
    for (modes ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        const mode_name = if (mode) |m| m.name else "interpreter";
        const options = if (mode) |m| m.options else null;
        for ([_][]const u8{ "t:c/host", "t:c/component" }) |provider| {
            var lines = std.mem.tokenizeAny(u8, @embedFile("cross_core_trap_resources_table"), "\r\n");
            while (lines.next()) |line| {
                if (line[0] == '#') continue;
                var words = std.mem.tokenizeScalar(u8, line, ' ');
                var path: [32]u8 = undefined;
                const name = try std.fmt.bufPrint(&path, "{s}/{s}", .{ provider, words.next().? });
                const expected = words.next().?;
                // The first resource has the number 0, which the guest must see as 1.
                resources.numbers.clearRetainingCapacity();
                var fixture = try Fixture.load(@embedFile("cross_core_trap_resources"), options);
                defer fixture.deinit();
                try fixture.inst.linkImports(providers);
                var buffer: [16]u8 = undefined;
                const actual = if (std.mem.indexOf(u8, name, "/return") != null) blk: {
                    var tasks: wamr.component_async.TaskManager = .{};
                    defer tasks.deinit(gpa);
                    break :blk if (executor.callComponentFuncAsync(fixture.inst, name, &.{}, &tasks, null, gpa)) |_| "ok" else |_| "bad";
                } else if (fixture.call(name)) |result| try std.fmt.bufPrint(&buffer, "{d}", .{result}) else |_| "bad";
                if (std.mem.eql(u8, expected, actual) and fixture.inst.hasTrapped() == std.mem.eql(u8, expected, "bad")) continue;
                std.debug.print("mode {s}, {s}: {s} instead of {s}\n", .{ mode_name, name, actual, expected });
                wrong += 1;
            }
        }

        // The host gets the representation of the resource and not the number of the guest.
        errdefer std.debug.print("mode {s}, make-async\n", .{mode_name});
        var fixture = try Fixture.load(@embedFile("cross_core_trap_resources"), options);
        defer fixture.deinit();
        try fixture.inst.linkImports(providers);
        var tasks: wamr.component_async.TaskManager = .{};
        defer tasks.deinit(gpa);
        const task = try executor.callComponentFuncAsync(fixture.inst, "t:c/definer/make-async", &.{.{ .u32 = 70 }}, &tasks, null, gpa);
        const values = (try tasks.copyReturnValues(task, gpa)).?;
        defer gpa.free(values);
        try std.testing.expectEqualSlices(u64, &.{ 0, 71, 0 }, values);
    }
    try std.testing.expectEqual(0, wrong);
}

test "poll waits for the pollables in the list" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const adapter_mod = wamr.wasi_cli_adapter;
    for (modes ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        errdefer std.debug.print("mode {s}\n", .{if (mode) |m| m.name else "interpreter"});
        var adapter = adapter_mod.WasiCliAdapter.init(gpa);
        defer adapter.deinit();
        var fixture = try Fixture.load(@embedFile("cross_core_trap_poll"), if (mode) |m| m.options else null);
        defer fixture.deinit();
        var providers: std.StringHashMapUnmanaged(wamr.component_instance.ImportBinding) = .empty;
        defer providers.deinit(gpa);
        try adapter_mod.populateWasiProviders(&adapter, fixture.inst.component, &providers);
        try fixture.inst.linkImports(providers);
        try std.testing.expectEqual(11, try fixture.call("poll"));
        try std.testing.expectError(error.TrapInCoreFunction, fixture.call("poll-nothing"));
    }
}

test "cancelling a task leaves the component usable only if the guest returns" {
    if (comptime !aot_harness.can_exec_aot or !config.lib_wasi_threads) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const Host = struct {
        fn cancel(_: ?*anyopaque, _: *ComponentInstance, _: []const InterfaceValue, _: []InterfaceValue, _: std.mem.Allocator) anyerror!void {
            const tasks = wamr.execution_context.current().?.taskManager(wamr.component_async.TaskManager).?;
            try std.testing.expect(tasks.tryCancelTask(tasks.currentTask().?));
        }
    };
    var host: wamr.component_instance.HostInstance = .{};
    defer host.deinit(gpa);
    try host.members.put(gpa, "cancel", .{ .func = .{ .call = &Host.cancel } });
    var providers: std.StringHashMapUnmanaged(wamr.component_instance.ImportBinding) = .empty;
    defer providers.deinit(gpa);
    try providers.put(gpa, "t:h/h", .{ .host_instance = &host });

    for (modes ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        errdefer std.debug.print("mode {s}\n", .{if (mode) |m| m.name else "interpreter"});
        for ([_][]const u8{ "loop", "wait", "give-up" }) |name| {
            errdefer std.debug.print("export {s}\n", .{name});
            var fixture = try Fixture.load(@embedFile("cross_core_trap_cancel"), if (mode) |m| m.options else null);
            defer fixture.deinit();
            try fixture.inst.linkImports(providers);
            var tasks: wamr.component_async.TaskManager = .{};
            defer tasks.deinit(gpa);
            const task = executor.callComponentFuncAsync(fixture.inst, name, &.{}, &tasks, null, gpa);
            const returned = !std.meta.isError(task);
            if (returned) try std.testing.expectEqual(.cancelled, tasks.getState(try task).?);
            // Native code does not look for a cancelled task in a loop.
            const returns = std.mem.eql(u8, name, "give-up") or (mode != null and std.mem.eql(u8, name, "loop"));
            try std.testing.expectEqual(returns, returned);
            if (returned) {
                try std.testing.expectEqual(7, try fixture.call("ok"));
            } else {
                try std.testing.expectError(error.CannotEnterInstance, fixture.call("ok"));
            }
        }
    }
}

test "a trap in another thread of the component counts, also after the first one returned" {
    if (comptime !aot_harness.can_exec_aot or builtin.single_threaded) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    for (modes ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        errdefer std.debug.print("mode {s}\n", .{if (mode) |m| m.name else "interpreter"});
        for ([_][]const u8{ "waits", "leaves" }) |name| {
            errdefer std.debug.print("export {s}\n", .{name});
            var fixture = try Fixture.init(@embedFile("cross_core_trap_thread"), if (mode) |m| m.options else null);
            defer fixture.deinit();
            try std.testing.expectEqual(7, try fixture.call("ok"));
            var tasks: wamr.component_async.TaskManager = .{};
            defer tasks.deinit(gpa);
            const task = executor.callComponentFuncAsync(fixture.inst, name, &.{}, &tasks, null, gpa);
            if (std.mem.eql(u8, name, "waits")) try std.testing.expect(std.meta.isError(task));
            try std.testing.expectError(error.CannotEnterInstance, fixture.call("ok"));
        }
    }
}

test "a component gets results before other threads of the callee run" {
    if (comptime !aot_harness.can_exec_aot or builtin.single_threaded) return error.SkipZigTest;
    for (modes ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        errdefer std.debug.print("mode {s}\n", .{if (mode) |m| m.name else "interpreter"});
        var fixture = try Fixture.init(@embedFile("cross_core_trap_ready-thread"), if (mode) |m| m.options else null);
        defer fixture.deinit();
        try std.testing.expectEqual(7, try fixture.call("text"));
    }
}

test "a component gets results before their post-return function frees them" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    for (modes ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        errdefer std.debug.print("mode {s}\n", .{if (mode) |m| m.name else "interpreter"});
        // The second three went through a component in between.
        for ([_][]const u8{ "text", "texts", "maybe", "t:c/relayed/text", "t:c/relayed/texts", "t:c/relayed/maybe" }) |name| {
            errdefer std.debug.print("export {s}\n", .{name});
            // $K has overwritten its data after the first call.
            var fixture = try Fixture.init(@embedFile("cross_core_trap_post-return"), if (mode) |m| m.options else null);
            defer fixture.deinit();
            try std.testing.expectEqual(7, try fixture.call(name));
        }
    }
}

test "the host gets results before their post-return function frees them" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    for (modes ++ (if (config.interp) [_]?Mode{null} else [_]?Mode{})) |mode| {
        errdefer std.debug.print("mode {s}\n", .{if (mode) |m| m.name else "interpreter"});
        // A lazily compiled module can only have one instance, and this one has two.
        if (mode != null and mode.?.options.lazy_jit) continue;
        for ([_][]const u8{ "text", "texts", "maybe" }) |name| {
            errdefer std.debug.print("export {s}\n", .{name});
            var fixture = try Fixture.init(@embedFile("cross_core_trap_post-return"), if (mode) |m| m.options else null);
            defer fixture.deinit();
            var memory: wamr.component_transfer.HostMemory = .{ .allocator = gpa };
            defer memory.deinit();
            var path: [32]u8 = undefined;
            var results: [1]InterfaceValue = undefined;
            try executor.callComponentFuncInto(fixture.inst, try std.fmt.bufPrint(&path, "t:k/k/{s}", .{name}), &.{}, &results, &memory, null, gpa);
            defer results[0].deinit(gpa);
            const data = memory.memory.data;
            switch (results[0]) {
                .string => |text| try std.testing.expectEqualStrings("hello", data[text.ptr..][0..text.len]),
                .list => |list| {
                    try std.testing.expectEqual(2, list.len);
                    try std.testing.expectEqualStrings("hello", try storedString(data, list.ptr));
                    try std.testing.expectEqualStrings("world!", try storedString(data, list.ptr + 8));
                },
                .result_val => |result| {
                    try std.testing.expect(result.is_ok);
                    const text = result.payload.?.string;
                    try std.testing.expectEqualStrings("world!", data[text.ptr..][0..text.len]);
                },
                else => return error.TestUnexpectedResult,
            }
        }
    }
}

/// The string whose pointer and length are at `at`.
fn storedString(memory: []const u8, at: u32) ![]const u8 {
    const ptr = std.mem.readInt(u32, memory[at..][0..4], .little);
    const len = std.mem.readInt(u32, memory[at + 4 ..][0..4], .little);
    if (@as(u64, ptr) + len > memory.len) return error.TestUnexpectedResult;
    return memory[ptr..][0..len];
}

test "GOAWAY after a trap tells which HTTP/2 requests the component did not see" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const adapter_mod = wamr.wasi_cli_adapter;
    const http2 = adapter_mod.http2;
    // A stream opens without its end. It ends with DATA, or with a trailer block that
    // is one HEADERS frame or continues in a second one.
    const Step = union(enum) { open: u31, data: u31, trailers: u31, split_trailers: u31 };
    // The first request that ends passes, and the second one traps.
    for ([_]struct { steps: []const Step, last: u31, refused: []const u31 }{
        .{ .steps = &.{ .{ .open = 1 }, .{ .data = 1 }, .{ .open = 3 }, .{ .open = 5 }, .{ .data = 3 } }, .last = 3, .refused = &.{} },
        .{ .steps = &.{ .{ .open = 1 }, .{ .data = 1 }, .{ .open = 3 }, .{ .open = 5 }, .{ .open = 7 }, .{ .data = 5 } }, .last = 5, .refused = &.{3} },
        .{ .steps = &.{ .{ .open = 1 }, .{ .open = 3 }, .{ .open = 5 }, .{ .open = 7 }, .{ .data = 5 }, .{ .data = 3 } }, .last = 5, .refused = &.{1} },
        .{ .steps = &.{ .{ .open = 1 }, .{ .trailers = 1 }, .{ .open = 3 }, .{ .open = 5 }, .{ .open = 7 }, .{ .trailers = 5 } }, .last = 5, .refused = &.{3} },
        .{ .steps = &.{ .{ .open = 1 }, .{ .split_trailers = 1 }, .{ .open = 3 }, .{ .open = 5 }, .{ .open = 7 }, .{ .split_trailers = 5 } }, .last = 5, .refused = &.{3} },
    }, 0..) |case, case_index| {
        errdefer std.debug.print("case {d}\n", .{case_index});
        var adapter = adapter_mod.WasiCliAdapter.init(gpa);
        defer adapter.deinit();
        var fixture = try Fixture.load(@embedFile("cross_core_trap_http"), .{});
        defer fixture.deinit();
        var providers: std.StringHashMapUnmanaged(wamr.component_instance.ImportBinding) = .empty;
        defer providers.deinit(gpa);
        try adapter_mod.populateWasiProviders(&adapter, fixture.inst.component, &providers);
        try fixture.inst.linkImports(providers);
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        var wire: std.ArrayList(u8) = .empty;
        try wire.appendSlice(arena, http2.client_preface);
        try wire.appendSlice(arena, try http2.encodeSettings(arena, &.{}));
        var encoder = http2.Encoder.init(arena);
        for (case.steps) |step| switch (step) {
            .open => |id| try wire.appendSlice(arena, try http2.encodeHeadersFrame(arena, id, try encoder.encodeRequestHeaders("POST", "http", "localhost", "/", &.{}), false, true)),
            .data => |id| try wire.appendSlice(arena, try http2.encodeDataFrame(arena, id, "", true)),
            .trailers, .split_trailers => |id| {
                const block = try encoder.encodeTrailerHeaders(&.{.{ .name = "x-end", .value = "1" }});
                const first = if (step == .trailers) block.len else 1;
                try wire.appendSlice(arena, try http2.encodeHeadersFrame(arena, id, block[0..first], true, step == .trailers));
                if (step == .split_trailers) try wire.appendSlice(arena, try http2.encodeContinuationFrame(arena, id, block[first..], true));
            },
        };
        // The connection must end before this one.
        try wire.appendSlice(arena, try http2.encodeDataFrame(arena, 7, "late", false));

        var input = wamr.wasi_p2_streams.InputStream.fromBuffer(wire.items);
        var output = wamr.wasi_p2_streams.OutputStream.toBuffer();
        defer output.deinit(gpa);
        adapter.serveOneHttpConnectionStream(fixture.inst, "wasi:http/incoming-handler@0.2.6/handle", &input, &output);

        var refused: std.ArrayList(u31) = .empty;
        var last: ?u31 = null;
        var rest = output.getBufferContents();
        while (rest.len > 0) {
            const header = http2.FrameHeader.decode(rest[0..http2.frame_header_len].*);
            const payload = rest[http2.frame_header_len..][0..header.length];
            rest = rest[http2.frame_header_len + payload.len ..];
            try std.testing.expectEqual(null, last);
            switch (header.frame_type) {
                .rst_stream => {
                    try std.testing.expectEqual(.refused_stream, try http2.decodeRstStream(payload, header.stream_id));
                    try refused.append(arena, header.stream_id);
                },
                .goaway => last = (try http2.decodeGoaway(payload, header.stream_id)).last_stream_id,
                else => {},
            }
        }
        try std.testing.expectEqual(case.last, last);
        try std.testing.expectEqualSlices(u31, case.refused, refused.items);
    }
}

/// `wamr serve` with the component http.wasm in a thread.
const Server = struct {
    address: std.Io.net.IpAddress,
    precompiled: aot_compile.InMemoryPrecompiled,
    allocator: std.mem.Allocator,
    requests: usize,
    thread: std.Thread = undefined,
    result: anyerror!void = {},

    const wasm = @embedFile("cross_core_trap_http");

    fn init(allocator: std.mem.Allocator, requests: usize) !Server {
        const io = std.testing.io;
        const any: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } };
        var probe = try any.listen(io, .{});
        defer probe.deinit(io);
        return .{
            .address = probe.socket.address,
            .precompiled = try aot_compile.precompileComponentInMemory(std.testing.allocator, wasm, .{}),
            .allocator = allocator,
            .requests = requests,
        };
    }

    fn start(self: *Server) !void {
        self.thread = try std.Thread.spawn(.{}, run, .{self});
    }

    fn run(self: *Server) void {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        var adapter = wamr.wasi_cli_adapter.WasiCliAdapter.init(self.allocator);
        defer adapter.deinit();
        var options = self.precompiled.instantiationOptions();
        options.aot_only = true;
        self.result = wamr.wasi_cli_adapter.serveHttpComponentBytes(wasm, arena.allocator(), &adapter, .{
            .listen_address = self.address,
            .max_requests = self.requests,
        }, options);
    }

    /// An instance lets its first request through and traps at the second one.
    fn trap(self: *const Server) !void {
        for ([_][]const u8{ "did not set response", "trapped" }) |expected| {
            const response = try request(self.address, std.testing.allocator);
            defer std.testing.allocator.free(response);
            try std.testing.expect(std.mem.indexOf(u8, response, expected) != null);
        }
    }

    fn deinit(self: *Server) !void {
        self.thread.join();
        self.precompiled.deinit();
        try self.result;
    }
};

test "serve continues with a new instance after a trap" {
    if (comptime !aot_harness.can_exec_aot or builtin.os.tag == .windows) return error.SkipZigTest;
    var server = try Server.init(std.testing.allocator, 4);
    try server.start();
    for (0..2) |_| try server.trap();
    try server.deinit();
}

test "serve returns the memory of a replaced instance to the system" {
    if (comptime !aot_harness.can_exec_aot or builtin.os.tag == .windows) return error.SkipZigTest;
    // The allocator of `wamr` does not reuse all memory that it gets back. This one
    // reuses nothing, so its size is all that the server ever took from it.
    var memory = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer memory.deinit();
    const traps = 20;
    var server = try Server.init(memory.allocator(), 2 * traps);
    try server.start();
    for (0..traps) |_| try server.trap();
    try server.deinit();
    try std.testing.expect(memory.queryCapacity() < traps * 64 * 1024);
}

fn request(address: std.Io.net.IpAddress, allocator: std.mem.Allocator) ![]u8 {
    const io = std.testing.io;
    const stream = for (0..500) |_| {
        break address.connect(io, .{ .mode = .stream }) catch {
            try io.sleep(.fromMilliseconds(10), .awake);
            continue;
        };
    } else return error.ServerNotListening;
    defer stream.close(io);
    var writer = stream.writer(io, &.{});
    try writer.interface.writeAll("GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    var buffer: [256]u8 = undefined;
    var reader = stream.reader(io, &buffer);
    return reader.interface.allocRemaining(allocator, .limited(4096));
}
