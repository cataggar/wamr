//! WAMR — Idiomatic Zig embedding API.
//!
//! Usage:
//!   const wamr = @import("wamr");
//!   var runtime = wamr.Runtime.init(allocator);
//!   defer runtime.deinit();
//!   var module = try runtime.loadModule(wasm_bytes);
//!   defer module.deinit();
//!   var instance = try module.instantiate();
//!   defer instance.deinit();
//!   const result = try instance.callI32("add", &.{ 3, 4 });

const std = @import("std");
const types = @import("../runtime/common/types.zig");
const loader_mod = @import("../runtime/interpreter/loader.zig");
const instance_mod = @import("../runtime/interpreter/instance.zig");
const interp = @import("../runtime/interpreter/interp.zig");
const ExecEnv = @import("../runtime/common/exec_env.zig").ExecEnv;
const timeout_watchdog = @import("../runtime/common/timeout_watchdog.zig");
const comp_types = @import("../component/types.zig");
const comp_loader = @import("../component/loader.zig");
const comp_instance = @import("../component/instance.zig");
const canon_comptime = @import("../component/canon_comptime.zig");
const core_backend = @import("../component/core_backend.zig");
const comp_aot = @import("../component/aot.zig");

/// Comptime Canonical ABI reflection and WAMR host/guest binding engine.
pub const canon = canon_comptime;

/// Named component import binding entry for `ComponentInstance.linkImports`.
pub const ImportProvider = struct {
    name: []const u8,
    binding: comp_instance.ImportBinding,
};

/// Host function registration types.
pub const host = @import("host.zig");
pub const HostContext = host.HostContext;
pub const HostImports = host.HostImports;

/// Sandboxing resource limits for embedding untrusted WebAssembly modules.
///
/// Use `SandboxOptions.safe_default` for finite fuel, linear memory, and table
/// bounds suitable for untrusted guest execution, or `SandboxOptions.unmetered`
/// to explicitly opt out of host-imposed resource caps.
pub const SandboxOptions = struct {
    /// Deterministic instruction fuel budget (`null` = unmetered).
    fuel: ?u64 = null,
    /// Optional cooperative wall-clock timeout in milliseconds (`null` = none).
    timeout_ms: ?u64 = null,
    /// Maximum linear memory size in bytes (`null` = module/spec default).
    max_memory_bytes: ?u64 = null,
    /// Maximum table element count (`null` = module/spec default).
    max_table_elements: ?u32 = null,

    /// Bounded-by-default preset for untrusted guest modules:
    ///   * 10,000,000 instructions of fuel
    ///   * 16 MiB maximum linear memory (256 Wasm pages)
    ///   * 10,000 maximum table elements
    pub const safe_default: SandboxOptions = .{
        .fuel = 10_000_000,
        .timeout_ms = null,
        .max_memory_bytes = 16 * 1024 * 1024,
        .max_table_elements = 10_000,
    };

    /// Explicit opt-out: no host-imposed fuel, timeout, memory, or table caps.
    pub const unmetered: SandboxOptions = .{
        .fuel = null,
        .timeout_ms = null,
        .max_memory_bytes = null,
        .max_table_elements = null,
    };

    /// Convert `max_memory_bytes` to whole 64 KiB Wasm pages without overflow.
    pub fn maxMemoryPages(self: SandboxOptions) ?u32 {
        const bytes = self.max_memory_bytes orelse return null;
        const pages = bytes / types.MemoryInstance.page_size;
        return @intCast(@min(pages, @as(u64, std.math.maxInt(u32))));
    }
};

/// The WAMR runtime — manages the lifecycle of modules and instances.
pub const Runtime = struct {
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) Runtime {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Runtime) void {
        _ = self;
    }

    /// Load a WebAssembly module from binary data.
    /// Returns error.IsComponent if the binary is a component (use loadComponent instead).
    pub fn loadModule(self: *Runtime, wasm_bytes: []const u8) !Module {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        errdefer arena.deinit();
        const mod = try loader_mod.load(wasm_bytes, arena.allocator());
        return .{ .inner = mod, .arena = arena, .allocator = self.allocator };
    }

    /// Load a WebAssembly Component from binary data.
    pub fn loadComponent(self: *Runtime, wasm_bytes: []const u8) !Component {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        errdefer arena.deinit();
        const comp = try comp_loader.load(wasm_bytes, arena.allocator());
        return .{ .inner = comp, .arena = arena, .allocator = self.allocator };
    }
};

/// A loaded WebAssembly module (not yet instantiated).
pub const Module = struct {
    inner: types.WasmModule,
    arena: std.heap.ArenaAllocator,
    allocator: std.mem.Allocator,

    /// Free all memory allocated during module loading.
    pub fn deinit(self: *Module) void {
        self.arena.deinit();
    }

    /// Instantiate this module, creating runnable memory/tables/globals.
    pub fn instantiate(self: *Module) !Instance {
        const inst = try instance_mod.instantiate(&self.inner, self.allocator);
        return .{ .inner = inst, .allocator = self.allocator };
    }

    /// Instantiate this module with sandboxing limits (fuel, timeout, linear
    /// memory cap, and table element cap). Prefer `SandboxOptions.safe_default`
    /// for untrusted modules or `SandboxOptions.unmetered` to opt out.
    pub fn instantiateWithSandbox(self: *Module, sandbox: SandboxOptions) !Instance {
        const inst = try instance_mod.instantiateWithOptions(&self.inner, self.allocator, .{
            .defer_start = true,
            .max_memory_pages = sandbox.maxMemoryPages(),
            .max_table_elements = sandbox.max_table_elements,
        });
        errdefer instance_mod.destroy(inst);
        if (self.inner.start_function != null) {
            try executeStartWithSandbox(inst, sandbox);
        }
        return .{ .inner = inst, .allocator = self.allocator, .sandbox = sandbox };
    }

    /// Instantiate with pre-resolved imports.
    pub fn instantiateWithImports(self: *Module, import_ctx: instance_mod.ImportContext) !Instance {
        const inst = try instance_mod.instantiateWithImports(&self.inner, self.allocator, import_ctx);
        return .{ .inner = inst, .allocator = self.allocator };
    }

    /// Instantiate with comptime-typed host functions.
    /// Custom host functions take priority; unmatched imports fall back to WASI.
    pub fn instantiateWithHosts(self: *Module, comptime HostImportsT: type) !Instance {
        const inst = try instance_mod.instantiateWithHosts(&self.inner, self.allocator, HostImportsT);
        return .{ .inner = inst, .allocator = self.allocator };
    }

    /// Find an exported function by name.
    pub fn findExport(self: *const Module, name: []const u8, kind: types.ExternalKind) ?types.ExportDesc {
        return self.inner.findExport(name, kind);
    }
};

/// A loaded WebAssembly Component (not yet instantiated).
pub const Component = struct {
    inner: comp_types.Component,
    arena: std.heap.ArenaAllocator,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *Component) void {
        self.arena.deinit();
    }

    /// Instantiate this component.
    pub fn instantiate(self: *Component) !ComponentInstance {
        const inst = try comp_instance.instantiate(&self.inner, self.allocator);
        return .{ .inner = inst, .allocator = self.allocator };
    }

    /// Instantiate this component with explicit backend options (e.g. precompiled AOT cores).
    pub fn instantiateWithOptions(self: *Component, options: core_backend.Options) !ComponentInstance {
        const inst = try comp_instance.instantiateWithOptions(&self.inner, self.allocator, options);
        return .{ .inner = inst, .allocator = self.allocator };
    }

    /// Instantiate this component using in-memory embedded AOT `.cwasm` cores.
    pub fn instantiateEmbedded(
        self: *Component,
        component_bytes: []const u8,
        embedded_cores: []const comp_aot.EmbeddedCoreInput,
    ) !ComponentInstance {
        _ = component_bytes;
        const manifest = try comp_aot.resolveEmbeddedCoresForComponent(
            self.arena.allocator(),
            &self.inner,
            embedded_cores,
        );
        return self.instantiateWithOptions(manifest.instantiationOptions());
    }
};

/// A running Component instance.
pub const ComponentInstance = struct {
    inner: *comp_instance.ComponentInstance,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *ComponentInstance) void {
        self.inner.deinit();
    }

    /// Look up an exported function by name.
    pub fn getExport(self: *const ComponentInstance, name: []const u8) ?comp_instance.ComponentInstance.ExportedFunc {
        return self.inner.getExport(name);
    }

    /// Link host or component imports into this instance and run any deferred
    /// core `(start)` functions. Accepts either a `std.StringHashMapUnmanaged(comp_instance.ImportBinding)`
    /// or a slice of `ImportProvider` (`{ .name = ..., .binding = ... }`).
    pub fn linkImports(self: *ComponentInstance, providers: anytype) !void {
        const P = @TypeOf(providers);
        if (P == std.StringHashMapUnmanaged(comp_instance.ImportBinding)) {
            return self.inner.linkImports(providers);
        }
        var map: std.StringHashMapUnmanaged(comp_instance.ImportBinding) = .empty;
        defer map.deinit(self.allocator);
        for (providers) |entry| {
            try map.put(self.allocator, entry.name, entry.binding);
        }
        return self.inner.linkImports(map);
    }

    /// Invoke an exported component function using comptime Canonical ABI
    /// lowering and lifting (`canon_comptime.CanonLower`).
    pub fn callTyped(
        self: *ComponentInstance,
        comptime FnType: type,
        name: []const u8,
        args: canon_comptime.CanonLower(FnType, .{}).ArgsTuple,
    ) !canon_comptime.CanonLower(FnType, .{}).ZigReturn {
        return canon_comptime.callTypedExport(FnType, .{}, self.inner, name, args, self.allocator);
    }

    /// Invoke an exported component function using comptime Canonical ABI
    /// lowering and lifting with explicit `CallOptions` / `Arch`.
    pub fn callTypedWithOptions(
        self: *ComponentInstance,
        comptime FnType: type,
        comptime opts: anytype,
        name: []const u8,
        args: canon_comptime.CanonLower(FnType, opts).ArgsTuple,
    ) !canon_comptime.CanonLower(FnType, opts).ZigReturn {
        return canon_comptime.callTypedExport(FnType, opts, self.inner, name, args, self.allocator);
    }
};

const SandboxCancelTarget = struct {
    flag: *std.atomic.Value(u32),
    inst: *types.ModuleInstance,

    fn trigger(ctx: ?*anyopaque) void {
        const self: *SandboxCancelTarget = @ptrCast(@alignCast(ctx.?));
        self.flag.store(1, .release);
        for (self.inst.memories) |mem| _ = mem.cancelWaiters() catch {};
    }
};

fn executeStartWithSandbox(inst: *types.ModuleInstance, sandbox: SandboxOptions) !void {
    var cancel_flag = std.atomic.Value(u32).init(0);
    var target = SandboxCancelTarget{ .flag = &cancel_flag, .inst = inst };
    const io = std.Io.Threaded.global_single_threaded.io();
    var wd = timeout_watchdog.Watchdog.init(io);
    try wd.start(sandbox.timeout_ms, SandboxCancelTarget.trigger, @ptrCast(&target), true);
    defer {
        wd.stop();
        for (inst.memories) |mem| mem.resetWaiterCancel();
    }
    instance_mod.runStartFunctionWithOptions(inst, .{
        .fuel = sandbox.fuel orelse std.math.maxInt(u64),
        .cancel_flag = if (sandbox.timeout_ms != null) &cancel_flag else null,
    }) catch |err| {
        wd.stop();
        if (wd.didTimeout()) return error.ExecutionTimedOut;
        return err;
    };
}

fn executeFuncWithSandbox(env: *ExecEnv, func_idx: u32, sandbox: SandboxOptions) !void {
    var cancel_flag = std.atomic.Value(u32).init(0);
    var target = SandboxCancelTarget{ .flag = &cancel_flag, .inst = env.module_inst };
    const io = std.Io.Threaded.global_single_threaded.io();
    var wd = timeout_watchdog.Watchdog.init(io);
    try wd.start(sandbox.timeout_ms, SandboxCancelTarget.trigger, @ptrCast(&target), true);
    defer {
        wd.stop();
        for (env.module_inst.memories) |mem| mem.resetWaiterCancel();
    }
    interp.executeFunctionWithOptions(env, func_idx, .{
        .fuel = sandbox.fuel orelse std.math.maxInt(u64),
        .cancel_flag = if (sandbox.timeout_ms != null) &cancel_flag else null,
    }) catch |err| {
        wd.stop();
        if (wd.didTimeout()) return error.ExecutionTimedOut;
        return err;
    };
}

/// A running WebAssembly module instance.
pub const Instance = struct {
    inner: *types.ModuleInstance,
    allocator: std.mem.Allocator,
    sandbox: ?SandboxOptions = null,

    pub fn deinit(self: *Instance) void {
        instance_mod.destroy(self.inner);
    }

    /// Call an exported function with typed arguments, returning typed results.
    /// Caller owns the returned slice and must free it with `self.allocator`.
    pub fn call(self: *Instance, name: []const u8, args: []const types.Value) ![]types.Value {
        if (self.sandbox) |sb| return self.callWithSandbox(name, args, sb);
        const exp = self.inner.module.findExport(name, .function) orelse return error.FunctionNotFound;
        const func_idx = exp.index;

        var env = try ExecEnv.create(self.inner, 4096, self.allocator);
        defer env.destroy();

        for (args) |arg| {
            try env.push(arg);
        }

        try interp.executeFunction(env, func_idx);

        const module = self.inner.module;
        const func_type = module.getFuncType(func_idx) orelse return error.FunctionNotFound;
        const result_count = func_type.results.len;

        var results = try self.allocator.alloc(types.Value, result_count);
        errdefer self.allocator.free(results);

        var i: usize = result_count;
        while (i > 0) {
            i -= 1;
            results[i] = try env.pop();
        }

        return results;
    }

    /// Call an exported function with explicit sandboxing limits (`fuel`, `timeout_ms`).
    /// Caller owns the returned slice and must free it with `self.allocator`.
    pub fn callWithSandbox(
        self: *Instance,
        name: []const u8,
        args: []const types.Value,
        sandbox: SandboxOptions,
    ) ![]types.Value {
        const exp = self.inner.module.findExport(name, .function) orelse return error.FunctionNotFound;
        const func_idx = exp.index;

        var env = try ExecEnv.create(self.inner, 4096, self.allocator);
        defer env.destroy();

        for (args) |arg| {
            try env.push(arg);
        }

        try executeFuncWithSandbox(env, func_idx, sandbox);

        const module = self.inner.module;
        const func_type = module.getFuncType(func_idx) orelse return error.FunctionNotFound;
        const result_count = func_type.results.len;

        var results = try self.allocator.alloc(types.Value, result_count);
        errdefer self.allocator.free(results);

        var i: usize = result_count;
        while (i > 0) {
            i -= 1;
            results[i] = try env.pop();
        }

        return results;
    }

    /// Call a void-returning exported function with typed arguments.
    pub fn callVoid(self: *Instance, name: []const u8, args: []const types.Value) !void {
        const results = try self.call(name, args);
        self.allocator.free(results);
    }

    /// Call an exported function by name with i32 arguments, returning i32.
    pub fn callI32(self: *Instance, name: []const u8, args: []const i32) !i32 {
        const exp = self.inner.module.findExport(name, .function) orelse return error.FunctionNotFound;
        const func_idx = exp.index;

        var env = try ExecEnv.create(self.inner, 4096, self.allocator);
        defer env.destroy();

        for (args) |arg| {
            try env.pushI32(arg);
        }

        if (self.sandbox) |sb| {
            try executeFuncWithSandbox(env, func_idx, sb);
        } else {
            try interp.executeFunction(env, func_idx);
        }

        return env.popI32();
    }

    /// Get a memory instance by index.
    pub fn getMemory(self: *Instance, idx: u32) ?*types.MemoryInstance {
        return self.inner.getMemory(idx);
    }
};

// ── Tests ──────────────────────────────────────────────────────────────────

const testing = std.testing;

test {
    testing.refAllDecls(canon_comptime);
}

test "wamr: load and instantiate empty module" {
    var runtime = Runtime.init(testing.allocator);
    defer runtime.deinit();
    const data = [_]u8{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 };
    var module = try runtime.loadModule(&data);
    defer module.deinit();
    var instance = try module.instantiate();
    defer instance.deinit();
}

test "wamr: call exported i32.add function" {
    // (func (export "add") (param i32 i32) (result i32) local.get 0 local.get 1 i32.add)
    const wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        // type section: 1 type — (param i32 i32) (result i32)
        0x01, 0x07, 0x01, 0x60, 0x02, 0x7F, 0x7F, 0x01,
        0x7F,
        // function section: 1 function, type index 0
        0x03, 0x02, 0x01, 0x00,
        // export section: "add" -> func 0
        0x07, 0x07, 0x01,
        0x03, 0x61, 0x64, 0x64, 0x00, 0x00,
        // code section: 1 body
        0x0A, 0x09, 0x01, // section id, size, count
        0x07, 0x00, // body size, local decl count
        0x20, 0x00, // local.get 0
        0x20, 0x01, // local.get 1
        0x6A, // i32.add
        0x0B, // end
    };
    var runtime = Runtime.init(testing.allocator);
    defer runtime.deinit();
    var module = try runtime.loadModule(&wasm);
    defer module.deinit();
    var instance = try module.instantiate();
    defer instance.deinit();
    const result = try instance.callI32("add", &.{ 3, 4 });
    try testing.expectEqual(@as(i32, 7), result);
}

test "wamr: callI32 returns FunctionNotFound for missing export" {
    var runtime = Runtime.init(testing.allocator);
    defer runtime.deinit();
    const data = [_]u8{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 };
    var module = try runtime.loadModule(&data);
    defer module.deinit();
    var instance = try module.instantiate();
    defer instance.deinit();
    try testing.expectError(error.FunctionNotFound, instance.callI32("nope", &.{}));
}

test "wamr: findExport on loaded module" {
    const wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        // type section
        0x01, 0x07, 0x01, 0x60, 0x02, 0x7F, 0x7F, 0x01,
        0x7F,
        // function section
        0x03, 0x02, 0x01, 0x00,
        // export section: "add" -> func 0
        0x07, 0x07, 0x01,
        0x03, 0x61, 0x64, 0x64, 0x00, 0x00,
        // code section
        0x0A, 0x09,
        0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6A,
        0x0B,
    };
    var runtime = Runtime.init(testing.allocator);
    defer runtime.deinit();
    var module = try runtime.loadModule(&wasm);
    defer module.deinit();

    const exp = module.findExport("add", .function);
    try testing.expect(exp != null);
    try testing.expectEqualStrings("add", exp.?.name);
    try testing.expectEqual(types.ExternalKind.function, exp.?.kind);

    try testing.expect(module.findExport("missing", .function) == null);
}

test "wamr: load empty component" {
    var runtime = Runtime.init(testing.allocator);
    defer runtime.deinit();
    // Component preamble: magic + version=0x0d + layer=0x01
    const data = [_]u8{ 0x00, 0x61, 0x73, 0x6D, 0x0d, 0x00, 0x01, 0x00 };
    var component = try runtime.loadComponent(&data);
    defer component.deinit();

    var instance = try component.instantiate();
    defer instance.deinit();

    try testing.expect(instance.getExport("missing") == null);
}

test "wamr: loadModule rejects component binary" {
    var runtime = Runtime.init(testing.allocator);
    defer runtime.deinit();
    const data = [_]u8{ 0x00, 0x61, 0x73, 0x6D, 0x0d, 0x00, 0x01, 0x00 };
    try testing.expectError(error.IsComponent, runtime.loadModule(&data));
}

test "wamr: host function add via HostImports" {
    // Wasm module that imports (env, add) and exports "call_add":
    //   (import "env" "add" (func $add (param i32 i32) (result i32)))
    //   (func (export "call_add") (result i32)
    //     i32.const 3  i32.const 4  call $add)
    const wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
        // type section: 2 types
        0x01, 0x0b, 0x02,
        0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // type 0: (i32,i32)->i32
        0x60, 0x00, 0x01, 0x7f, // type 1: ()->i32
        // import section: 1 import
        0x02, 0x0b, 0x01,
        0x03, 'e', 'n', 'v', // module "env"
        0x03, 'a', 'd', 'd', // field "add"
        0x00, 0x00, // func, type 0
        // function section: 1 local function, type 1
        0x03, 0x02,
        0x01, 0x01,
        // export section: "call_add" -> func 1
        0x07, 0x0c,
        0x01, 0x08,
        'c',  'a',
        'l',  'l',
        '_',  'a',
        'd',  'd',
        0x00, 0x01,
        // code section
        0x0a, 0x0a,
        0x01,
        0x08, 0x00, // body size, 0 locals
        0x41, 0x03, // i32.const 3
        0x41, 0x04, // i32.const 4
        0x10, 0x00, // call func 0 (imported add)
        0x0b, // end
    };

    const MyHosts = host.HostImports(.{
        .{ "env", "add", struct {
            fn f(_: host.HostContext, a: i32, b: i32) i32 {
                return a + b;
            }
        }.f },
    });

    var runtime = Runtime.init(testing.allocator);
    defer runtime.deinit();
    var module = try runtime.loadModule(&wasm);
    defer module.deinit();
    var instance = try module.instantiateWithHosts(MyHosts);
    defer instance.deinit();

    const result = try instance.callI32("call_add", &.{});
    try testing.expectEqual(@as(i32, 7), result);
}

test "wamr: host function reads memory" {
    // Wasm module with memory that imports (env, sum_bytes):
    //   (memory 1)
    //   (import "env" "sum_bytes" (func $sum (param i32 i32) (result i32)))
    //   (data (i32.const 0) "\x0a\x14\x1e")  ;; bytes 10, 20, 30 at offset 0
    //   (func (export "test") (result i32)
    //     i32.const 0  i32.const 3  call $sum)
    const wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
        // type section: 2 types
        0x01, 0x0b, 0x02,
        0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // (i32,i32)->i32
        0x60, 0x00, 0x01, 0x7f, // ()->i32
        // import section
        0x02, 0x11, 0x01, 0x03,
        'e',  'n',  'v',  0x09,
        's',  'u',  'm',  '_',
        'b',  'y',  't',  'e',
        's',  0x00, 0x00,
        // function section
        0x03,
        0x02, 0x01, 0x01,
        // memory section
        0x05,
        0x03, 0x01, 0x00, 0x01,
        // export section: "test" -> func 1
        0x07, 0x08, 0x01, 0x04,
        't',  'e',  's',  't',
        0x00, 0x01,
        // code section
        0x0a, 0x0a,
        0x01, 0x08, 0x00,
        0x41, 0x00, // i32.const 0
        0x41, 0x03, // i32.const 3
        0x10, 0x00, // call $sum
        0x0b,
        // data section: 3 bytes at offset 0
        0x0b,
        0x09, 0x01,
        0x00, 0x41, 0x00, 0x0b, // active, offset = i32.const 0
        0x03, 0x0a, 0x14, 0x1e, // 3 bytes: 10, 20, 30
    };

    const MyHosts = host.HostImports(.{
        .{ "env", "sum_bytes", struct {
            fn f(ctx: host.HostContext, ptr: i32, len: i32) i32 {
                const mem = ctx.memory() orelse return -1;
                const start: u32 = @bitCast(ptr);
                const end: u32 = start + @as(u32, @bitCast(len));
                if (end > mem.len) return -1;
                var sum: i32 = 0;
                for (mem[start..end]) |b| sum += b;
                return sum;
            }
        }.f },
    });

    var runtime = Runtime.init(testing.allocator);
    defer runtime.deinit();
    var module = try runtime.loadModule(&wasm);
    defer module.deinit();
    var instance = try module.instantiateWithHosts(MyHosts);
    defer instance.deinit();

    const result = try instance.callI32("test", &.{});
    try testing.expectEqual(@as(i32, 60), result); // 10 + 20 + 30
}

test "wamr: ComponentInstance callTyped and linkImports via canon.makeHostFunc" {
    const core_wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
        // Type section: (i32, i32) -> i32
        0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01,
        0x7f,
        // Import section: "host"."mul" -> func 0
        0x02, 0x0c, 0x01, 0x04, 'h',  'o',  's',
        't',  0x03, 'm',  'u',  'l',  0x00, 0x00,
        // Function section: 1 function (index 1), type 0
        0x03,
        0x02, 0x01, 0x00,
        // Export section: "calc" -> func 1
        0x07, 0x08, 0x01, 0x04, 'c',
        'a',  'l',  'c',  0x00, 0x01,
        // Code section: call 0(a, b) + 5
        0x0a, 0x0d, 0x01,
        0x0b, 0x00, 0x20, 0x00, 0x20, 0x01, 0x10, 0x00,
        0x41, 0x05, 0x6a, 0x0b,
    };

    const core_modules = [_]comp_types.CoreModule{.{ .data = &core_wasm }};
    const core_inline_exports = [_]comp_types.CoreInlineExport{
        .{ .name = "mul", .sort_idx = .{ .sort = .func, .idx = 0 } },
    };
    const core_insts = [_]comp_types.CoreInstanceExpr{
        .{ .exports = &core_inline_exports },
        .{ .instantiate = .{
            .module_idx = 0,
            .args = &[_]comp_types.CoreInstantiateArg{
                .{ .name = "host", .instance_idx = 0 },
            },
        } },
    };
    const aliases = [_]comp_types.Alias{
        .{ .instance_export = .{
            .sort = .{ .core = .func },
            .instance_idx = 1,
            .name = "calc",
        } },
    };
    const params = [_]comp_types.NamedValType{
        .{ .name = "a", .type = .s32 },
        .{ .name = "b", .type = .s32 },
    };
    const type_defs = [_]comp_types.TypeDef{
        .{ .func = .{ .params = &params, .results = .{ .unnamed = .s32 } } },
    };
    const imports = [_]comp_types.ImportDecl{
        .{ .name = "mul", .desc = .{ .func = 0 } },
    };
    const canons = [_]comp_types.Canon{
        .{ .lower = .{ .func_idx = 0, .opts = &.{} } },
        .{ .lift = .{ .core_func_idx = 1, .type_idx = 0, .opts = &.{} } },
    };
    const exports_decl = [_]comp_types.ExportDecl{
        .{ .name = "calc", .desc = .{ .func = 1 }, .sort_idx = .{ .sort = .func, .idx = 1 } },
    };

    var comp = Component{
        .inner = .{
            .core_modules = &core_modules,
            .core_instances = &core_insts,
            .core_types = &.{},
            .components = &.{},
            .instances = &.{},
            .aliases = &aliases,
            .types = &type_defs,
            .canons = &canons,
            .imports = &imports,
            .exports = &exports_decl,
        },
        .arena = std.heap.ArenaAllocator.init(testing.allocator),
        .allocator = testing.allocator,
    };
    defer comp.arena.deinit();

    var inst = try comp.instantiateWithOptions(.{});
    defer inst.deinit();

    const Host = struct {
        fn mul(a: i32, b: i32) i32 {
            return a * b;
        }
    };

    const providers = [_]ImportProvider{
        .{ .name = "mul", .binding = .{ .host_func = canon.makeHostFunc(Host.mul) } },
    };
    try inst.linkImports(&providers);

    const out1 = try inst.callTyped(fn (i32, i32) i32, "calc", .{ 6, 7 });
    try testing.expectEqual(@as(i32, 47), out1);

    const out2 = try inst.callTypedWithOptions(fn (i32, i32) i32, .{ .arch = .wasm32 }, "calc", .{ 8, 9 });
    try testing.expectEqual(@as(i32, 77), out2);
}

test "wamr: SandboxOptions.safe_default vs unmetered enforces fuel, memory, and table limits" {
    try testing.expect(SandboxOptions.safe_default.fuel != null);
    try testing.expect(SandboxOptions.safe_default.max_memory_bytes != null);
    try testing.expect(SandboxOptions.safe_default.max_table_elements != null);
    try testing.expectEqual(@as(?u64, null), SandboxOptions.unmetered.fuel);
    try testing.expectEqual(@as(?u64, null), SandboxOptions.unmetered.max_memory_bytes);
    try testing.expectEqual(@as(?u32, null), SandboxOptions.unmetered.max_table_elements);
    try testing.expectEqual(@as(?u32, 256), SandboxOptions.safe_default.maxMemoryPages());

    // Module with infinite loop export "spin", memory(1) + "grow_mem", table(1) + "grow_tbl"
    const loop_wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        // type section: () -> ()
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        // func section: 1 func (type 0)
        0x03, 0x02,
        0x01, 0x00,
        // export section: "spin" -> func 0
        0x07, 0x08, 0x01, 0x04, 's',  'p',
        'i',  'n',  0x00, 0x00,
        // code section: loop br 0 end end
        0x0A, 0x09, 0x01, 0x07,
        0x00, 0x03, 0x40, 0x0C, 0x00, 0x0B, 0x0B,
    };
    var runtime = Runtime.init(testing.allocator);
    defer runtime.deinit();
    var loop_mod = try runtime.loadModule(&loop_wasm);
    defer loop_mod.deinit();

    // safe_default stops infinite loop via finite fuel
    var safe_inst = try loop_mod.instantiateWithSandbox(.{
        .fuel = 1000,
        .max_memory_bytes = SandboxOptions.safe_default.max_memory_bytes,
        .max_table_elements = SandboxOptions.safe_default.max_table_elements,
    });
    defer safe_inst.deinit();
    try testing.expectError(error.OutOfFuel, safe_inst.callVoid("spin", &.{}));

    // callWithSandbox enforces timeout cleanly
    var unmetered_inst = try loop_mod.instantiateWithSandbox(.unmetered);
    defer unmetered_inst.deinit();
    try testing.expectError(error.ExecutionTimedOut, unmetered_inst.callWithSandbox("spin", &.{}, .{ .timeout_ms = 30 }));

    // Module with (memory 1), (table 2 funcref), grow_mem(i32)->i32, grow_tbl(i32)->i32
    const res_wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        // type section: (i32) -> (i32)
        0x01, 0x06, 0x01, 0x60, 0x01, 0x7F, 0x01, 0x7F,
        // func section: 2 funcs (type 0, type 0)
        0x03, 0x03, 0x02, 0x00, 0x00,
        // table section: 1 funcref table min=2 no max
        0x04, 0x04, 0x01,
        0x70, 0x00, 0x02,
        // memory section: 1 memory min=1 no max
        0x05, 0x03, 0x01, 0x00, 0x01,
        // export section: "grow_mem" -> 0, "grow_tbl" -> 1
        0x07, 0x17, 0x02, 0x08, 'g',  'r',  'o',  'w',
        '_',  'm',  'e',  'm',  0x00, 0x00, 0x08, 'g',
        'r',  'o',  'w',  '_',  't',  'b',  'l',  0x00,
        0x01,
        // code section:
        // func 0: local.get 0; memory.grow 0; end
        // func 1: ref.null func; local.get 0; table.grow 0; end
        0x0A, 0x12, 0x02, 0x06, 0x00, 0x20, 0x00,
        0x40, 0x00, 0x0B, 0x09, 0x00, 0xD0, 0x70, 0x20,
        0x00, 0xFC, 0x0F, 0x00, 0x0B,
    };
    var res_mod = try runtime.loadModule(&res_wasm);
    defer res_mod.deinit();

    // Initial memory > cap is rejected
    try testing.expectError(error.MemoryLimitExceeded, res_mod.instantiateWithSandbox(.{ .max_memory_bytes = 32768 }));
    // Initial table > cap is rejected
    try testing.expectError(error.TableLimitExceeded, res_mod.instantiateWithSandbox(.{ .max_table_elements = 1 }));

    // Growth capped at 2 pages (128 KiB) and 4 table elements
    var capped = try res_mod.instantiateWithSandbox(.{
        .fuel = 100_000,
        .max_memory_bytes = 2 * 65536,
        .max_table_elements = 4,
    });
    defer capped.deinit();
    try testing.expectEqual(@as(i32, 1), try capped.callI32("grow_mem", &.{1}));
    try testing.expectEqual(@as(i32, -1), try capped.callI32("grow_mem", &.{1}));
    try testing.expectEqual(@as(i32, 2), try capped.callI32("grow_tbl", &.{2}));
    try testing.expectEqual(@as(i32, -1), try capped.callI32("grow_tbl", &.{1}));
}
