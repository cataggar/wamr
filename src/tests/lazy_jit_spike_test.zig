//! Lazy-JIT regression coverage: the #862 leaf-functions-only spike, and
//! its #887 (non-leaf x86_64), #888 (call_indirect/ref.func trampolines),
//! #890 (aarch64 backend parity), #891 (JitCodeCache integration), #892
//! (deferred IR-pass pipeline), and #894 (concurrent first-call
//! thread-safety) follow-ups.
const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");

const config = wamr.config;
const component_aot_compile = wamr.component_aot_compile;
const aot_loader_mod = wamr.aot_loader;
const aot_runtime_mod = wamr.aot_runtime;
const core_loader_mod = wamr.loader;
const frontend_mod = wamr.frontend;
const passes = wamr.passes;
const lazy_jit = wamr.lazy_jit;

// `host_trampolines.genericDispatcher` (used by #888's `TrampolinePool`,
// including the plain-`AotInstance` lazy slot kind this file exercises)
// unconditionally references `component/executor.zig`'s exported
// `wamrAotDispatch*` C-callable dispatch targets for the OTHER slot kinds
// it also handles. This test file otherwise never touches the
// component-model executor, so nothing forces Zig to analyze/emit that
// module — without this reference the standalone `zig test` build for
// this file fails to link with "undefined symbol: _wamrAotDispatch...".
comptime {
    _ = wamr.component_executor;
}

const can_exec_aot = switch (builtin.cpu.arch) {
    .x86_64, .aarch64 => true, // #890: lazy-JIT spike now runs on both native backends
    else => false,
};

const ThreadCount = 8;

fn sleepNs(ns: u64) void {
    const sec: i64 = @intCast(ns / std.time.ns_per_s);
    const nsec: i64 = @intCast(ns % std.time.ns_per_s);
    const ts = std.posix.timespec{ .sec = sec, .nsec = nsec };
    _ = std.posix.system.nanosleep(&ts, null);
}

/// Portable monotonic-clock read in nanoseconds (mirrors
/// `jit_fast_preset_test.zig`'s `nowNs` -- this repo's `std` has no
/// `std.time.Timer`).
fn nowNs() u64 {
    return switch (comptime builtin.os.tag) {
        .linux => blk: {
            const linux = std.os.linux;
            var ts: linux.timespec = undefined;
            const rc = linux.clock_gettime(.MONOTONIC, &ts);
            if (rc != 0) break :blk 0;
            break :blk @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
        },
        .macos, .ios, .tvos, .watchos, .visionos => blk: {
            var ts: std.c.timespec = undefined;
            if (std.c.clock_gettime(.MONOTONIC, &ts) != 0) break :blk 0;
            break :blk @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
        },
        else => 0,
    };
}

const SpinBarrier = struct {
    arrived: std.atomic.Value(u32) = .init(0),
    go: std.atomic.Value(bool) = .init(false),

    fn wait(self: *SpinBarrier, participants: u32) void {
        const seen = self.arrived.fetchAdd(1, .acq_rel) + 1;
        if (seen == participants) {
            self.go.store(true, .release);
            return;
        }

        var spins: u32 = 0;
        while (!self.go.load(.acquire)) {
            if (spins < 1024) {
                spins += 1;
                std.atomic.spinLoopHint();
            } else {
                spins = 0;
                std.Thread.yield() catch {};
            }
        }
    }
};

const LazyFixtureInstance = struct {
    gpa: std.mem.Allocator,
    cwasm: []u8,
    module: *aot_loader_mod.AotModule,
    inst: *aot_runtime_mod.AotInstance,
    driver: *component_aot_compile.LazyCompileDriver,
    add1_idx: u32,
    mul2_idx: u32,

    fn deinit(self: *LazyFixtureInstance) void {
        aot_runtime_mod.destroy(self.inst);
        self.driver.deinit();
        aot_loader_mod.unload(self.module, self.gpa);
        self.gpa.destroy(self.module);
        self.gpa.free(self.cwasm);
    }
};

fn setupLazyFixtureInstance(gpa: std.mem.Allocator) !LazyFixtureInstance {
    var lazy_out: component_aot_compile.LazyJitOut = .{};
    var lazy_out_ready = false;
    var lazy_out_owned_by_driver = false;
    errdefer if (lazy_out_ready and !lazy_out_owned_by_driver) {
        lazy_out.ir_module.deinit();
        if (lazy_out.lazy_local_indices.len > 0) gpa.free(lazy_out.lazy_local_indices);
        if (lazy_out.needs_trampoline.len > 0) gpa.free(lazy_out.needs_trampoline);
    };

    const cwasm = try component_aot_compile.compileCoreWasmCached(
        gpa,
        &lazy_fixture_wasm,
        .{ .lazy_jit = true },
        .{ .lazy_jit_out = &lazy_out },
    );
    lazy_out_ready = true;
    errdefer gpa.free(cwasm);

    // `instantiate()` keeps a borrowed `*AotModule` on the instance, so the
    // helper must give it storage that outlives this stack frame.
    const module = try gpa.create(aot_loader_mod.AotModule);
    errdefer gpa.destroy(module);
    module.* = try aot_loader_mod.load(cwasm, gpa);
    errdefer aot_loader_mod.unload(module, gpa);

    const inst = try aot_runtime_mod.instantiate(module, gpa);
    var driver: ?*component_aot_compile.LazyCompileDriver = null;
    errdefer {
        aot_runtime_mod.destroy(inst);
        if (driver) |d| d.deinit();
    }

    try aot_runtime_mod.mapCodeExecutable(inst);
    driver = try component_aot_compile.setupLazyJit(inst, lazy_out, gpa);
    lazy_out_owned_by_driver = true;

    const add1_idx = aot_runtime_mod.findExportFunc(inst, "add1") orelse return error.ExportNotFound;
    const mul2_idx = aot_runtime_mod.findExportFunc(inst, "mul2") orelse return error.ExportNotFound;

    return .{
        .gpa = gpa,
        .cwasm = cwasm,
        .module = module,
        .inst = inst,
        .driver = driver.?,
        .add1_idx = add1_idx,
        .mul2_idx = mul2_idx,
    };
}

fn countLazySlotsInState(
    inst: *const aot_runtime_mod.AotInstance,
    state: aot_runtime_mod.LazyJitState.SlotState,
) usize {
    var count: usize = 0;
    for (0..inst.lazy_jit.slot_states.len) |i| {
        if (inst.lazy_jit.slotState(i) == state) count += 1;
    }
    return count;
}

const TrackedCompileFn = struct {
    inner_ctx: *anyopaque,
    inner_fn: *const fn (ctx: *anyopaque, local_idx: u32) aot_runtime_mod.RuntimeError!aot_runtime_mod.LazyCompiledFunc,
    tracked_local_idx: u32,
    tracked_entries: std.atomic.Value(u32) = .init(0),
    fail_first_attempt: bool = false,
    delay_ns: u64 = 0,

    fn compileFn(ctx_opaque: *anyopaque, local_idx: u32) aot_runtime_mod.RuntimeError!aot_runtime_mod.LazyCompiledFunc {
        const self: *TrackedCompileFn = @ptrCast(@alignCast(ctx_opaque));
        if (local_idx == self.tracked_local_idx) {
            const attempt = self.tracked_entries.fetchAdd(1, .acq_rel);
            if (self.delay_ns != 0) sleepNs(self.delay_ns);
            if (self.fail_first_attempt and attempt == 0) return error.CodeMappingFailed;
        }
        return self.inner_fn(self.inner_ctx, local_idx);
    }
};

const LazyCallThreadCtx = struct {
    inst: *aot_runtime_mod.AotInstance,
    func_idx: u32,
    input: i32,
    barrier: *SpinBarrier,
};

const LazyCallThreadResult = struct {
    ok: bool = false,
    got: i32 = 0,
    want: i32 = 0,
    err_name: []const u8 = "",
};

fn callLazyExportThread(ctx: *const LazyCallThreadCtx, result: *LazyCallThreadResult) void {
    result.want = ctx.input + 1;
    // Without its own context, a thread borrows the instance's.
    var context: wamr.execution_context.ThreadExecutionContext = .{};
    const scope = context.enter();
    defer scope.deinit();
    ctx.barrier.wait(ThreadCount);

    var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;
    const results = aot_runtime_mod.callFuncScalar(
        ctx.inst,
        ctx.func_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = ctx.input }},
        &results_buf,
    ) catch |err| {
        result.err_name = @errorName(err);
        return;
    };

    result.got = switch (results[0]) {
        .i32 => |v| v,
        else => {
            result.err_name = "unexpected result type";
            return;
        },
    };
    result.ok = true;
}

// Generated via:
//   wasm-tools parse lazy_fixture.wat -o lazy_fixture.wasm
// (module
//   (func $add1 (export "add1") (param i32) (result i32)
//     local.get 0 i32.const 1 i32.add)
//   (func $mul2 (export "mul2") (param i32) (result i32)
//     local.get 0 i32.const 2 i32.mul)
//   (func $never_called (export "never_called") (param i32) (result i32)
//     local.get 0 i32.const 1 i32.sub))
const lazy_fixture_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x03, 0x04, 0x03, 0x00, 0x00, 0x00, 0x07, 0x1e,
    0x03, 0x04, 0x61, 0x64, 0x64, 0x31, 0x00, 0x00,
    0x04, 0x6d, 0x75, 0x6c, 0x32, 0x00, 0x01, 0x0c,
    0x6e, 0x65, 0x76, 0x65, 0x72, 0x5f, 0x63, 0x61,
    0x6c, 0x6c, 0x65, 0x64, 0x00, 0x02, 0x0a, 0x19,
    0x03, 0x07, 0x00, 0x20, 0x00, 0x41, 0x01, 0x6a,
    0x0b, 0x07, 0x00, 0x20, 0x00, 0x41, 0x02, 0x6c,
    0x0b, 0x07, 0x00, 0x20, 0x00, 0x41, 0x01, 0x6b,
    0x0b, 0x00, 0x22, 0x04, 0x6e, 0x61, 0x6d, 0x65,
    0x01, 0x1b, 0x03, 0x00, 0x04, 0x61, 0x64, 0x64,
    0x31, 0x01, 0x04, 0x6d, 0x75, 0x6c, 0x32, 0x02,
    0x0c, 0x6e, 0x65, 0x76, 0x65, 0x72, 0x5f, 0x63,
    0x61, 0x6c, 0x6c, 0x65, 0x64,
};
const eager_entry_local: usize = 0;
const lazy_add_local: usize = 1;
const eager_callee_local: usize = 2;
const lazy_to_eager_local: usize = 3;
const nested_callee_local: usize = 4;
const nested_tail_local: usize = 5;
const unused_leaf_local: usize = 6;
const unused_nonleaf_local: usize = 7;

const lazy_nonleaf_fixture_wasm = @embedFile("lazy_nonleaf_fixture.wasm");

fn localCodeLen(module: *const aot_loader_mod.AotModule, local_idx: usize) usize {
    const text = module.text_section orelse return 0;
    const start = module.func_offsets[local_idx];
    const end: u32 = if (local_idx + 1 < module.func_offsets.len)
        module.func_offsets[local_idx + 1]
    else
        @intCast(text.len);
    return @intCast(end - start);
}

fn callI32(inst: *aot_runtime_mod.AotInstance, func_idx: u32, arg: i32) !i32 {
    var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;
    const results = try aot_runtime_mod.callFuncScalar(
        inst,
        func_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = arg }},
        &results_buf,
    );
    return results[0].i32;
}

test "#887 lazy-JIT: stable stubs and lazy-body indirect calls cover non-leaf direct-call graphs" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !can_exec_aot) return error.SkipZigTest;
    // Non-leaf stub eligibility is x86_64-only (`via_funcptrs` local-call
    // lowering isn't implemented for aarch64 yet -- see #890's note in
    // `findLazyEligibleFunctions`).
    if (comptime builtin.cpu.arch != .x86_64) return error.SkipZigTest;

    const gpa = std.testing.allocator;

    var lazy_out: component_aot_compile.LazyJitOut = .{};
    const cwasm = try component_aot_compile.compileCoreWasmCached(
        gpa,
        lazy_nonleaf_fixture_wasm,
        .{ .lazy_jit = true },
        .{ .lazy_jit_out = &lazy_out },
    );
    defer gpa.free(cwasm);

    try std.testing.expectEqualSlices(
        u32,
        &.{ 1, 3, 4, 5, 6, 7 },
        lazy_out.lazy_local_indices,
    );

    var module = try aot_loader_mod.load(cwasm, gpa);
    defer aot_loader_mod.unload(&module, gpa);

    try std.testing.expect(module.text_section != null);
    // Only direct-call targets need stable entry stubs. Lazy roots resolve
    // through callFuncScalar before their first entry, so keeping stubs for
    // them would turn the deferred 200-function case into eager text.
    try std.testing.expect(localCodeLen(&module, lazy_add_local) > 0);
    try std.testing.expectEqual(@as(usize, 0), localCodeLen(&module, lazy_to_eager_local));
    try std.testing.expect(localCodeLen(&module, nested_callee_local) > 0);
    try std.testing.expectEqual(@as(usize, 0), localCodeLen(&module, nested_tail_local));
    try std.testing.expect(localCodeLen(&module, unused_leaf_local) > 0);
    try std.testing.expectEqual(@as(usize, 0), localCodeLen(&module, unused_nonleaf_local));

    const inst = try aot_runtime_mod.instantiate(&module, gpa);
    const driver = try component_aot_compile.setupLazyJit(inst, lazy_out, gpa);
    try aot_runtime_mod.mapCodeExecutable(inst);
    defer {
        aot_runtime_mod.destroy(inst);
        driver.deinit();
    }

    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.inactive, inst.lazy_jit.slotState(eager_entry_local));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(lazy_add_local));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.inactive, inst.lazy_jit.slotState(eager_callee_local));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(lazy_to_eager_local));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(nested_callee_local));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(nested_tail_local));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(unused_leaf_local));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(unused_nonleaf_local));

    const eager_entry_idx = aot_runtime_mod.findExportFunc(inst, "eager_entry") orelse return error.ExportNotFound;
    const lazy_to_eager_idx = aot_runtime_mod.findExportFunc(inst, "lazy_to_eager") orelse return error.ExportNotFound;
    const nested_tail_idx = aot_runtime_mod.findExportFunc(inst, "nested_tail") orelse return error.ExportNotFound;

    try std.testing.expectEqual(@as(i32, 42), try callI32(inst, eager_entry_idx, 41));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.ready, inst.lazy_jit.slotState(lazy_add_local));
    const lazy_add_addr = inst.lazy_jit.compiled[lazy_add_local].?.addr;
    try std.testing.expectEqual(
        @intFromPtr(lazy_add_addr),
        inst.funcptrs[@as(usize, module.import_function_count) + lazy_add_local],
    );
    try std.testing.expectEqual(@as(i32, 10), try callI32(inst, eager_entry_idx, 9));
    try std.testing.expectEqual(lazy_add_addr, inst.lazy_jit.compiled[lazy_add_local].?.addr);

    try std.testing.expectEqual(@as(i32, 42), try callI32(inst, lazy_to_eager_idx, 21));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.ready, inst.lazy_jit.slotState(lazy_to_eager_local));
    try std.testing.expect(inst.lazy_jit.compiled[lazy_to_eager_local] != null);
    try std.testing.expect(inst.lazy_jit.compiled[eager_callee_local] == null);

    try std.testing.expectEqual(@as(i32, 42), try callI32(inst, nested_tail_idx, 37));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.ready, inst.lazy_jit.slotState(nested_callee_local));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.ready, inst.lazy_jit.slotState(nested_tail_local));
    const nested_callee_addr = inst.lazy_jit.compiled[nested_callee_local].?.addr;
    const nested_tail_addr = inst.lazy_jit.compiled[nested_tail_local].?.addr;
    try std.testing.expectEqual(@as(i32, 105), try callI32(inst, nested_tail_idx, 100));
    try std.testing.expectEqual(nested_callee_addr, inst.lazy_jit.compiled[nested_callee_local].?.addr);
    try std.testing.expectEqual(nested_tail_addr, inst.lazy_jit.compiled[nested_tail_local].?.addr);

    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(unused_leaf_local));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(unused_nonleaf_local));
    try std.testing.expect(inst.lazy_jit.compiled[unused_leaf_local] == null);
    try std.testing.expect(inst.lazy_jit.compiled[unused_nonleaf_local] == null);
}

// Generated via:
//   wasm-tools parse lazy_call_indirect_fixture.wat -o lazy_call_indirect_fixture.wasm
// (module
//   (type $t0 (func (param i32) (result i32)))
//   (table 1 funcref)
//   (elem (i32.const 0) $target)
//   (func $target (param i32) (result i32)
//     local.get 0 i32.const 1 i32.add)
//   (func (export "call_indirect") (param i32) (result i32)
//     local.get 0 i32.const 0 call_indirect (type $t0)))
const lazy_call_indirect_fixture_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x03, 0x03, 0x02, 0x00, 0x00, 0x04, 0x04, 0x01,
    0x70, 0x00, 0x01, 0x07, 0x11, 0x01, 0x0d, 0x63,
    0x61, 0x6c, 0x6c, 0x5f, 0x69, 0x6e, 0x64, 0x69,
    0x72, 0x65, 0x63, 0x74, 0x00, 0x01, 0x09, 0x07,
    0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x00, 0x0a,
    0x13, 0x02, 0x07, 0x00, 0x20, 0x00, 0x41, 0x01,
    0x6a, 0x0b, 0x09, 0x00, 0x20, 0x00, 0x41, 0x00,
    0x11, 0x00, 0x00, 0x0b, 0x00, 0x17, 0x04, 0x6e,
    0x61, 0x6d, 0x65, 0x01, 0x09, 0x01, 0x00, 0x06,
    0x74, 0x61, 0x72, 0x67, 0x65, 0x74, 0x04, 0x05,
    0x01, 0x00, 0x02, 0x74, 0x30,
};

// Generated via:
//   wasm-tools parse lazy_ref_func_table_fixture.wat -o lazy_ref_func_table_fixture.wasm
// (module
//   (type $t0 (func (param i32) (result i32)))
//   (table 1 funcref)
//   (elem declare func $target)
//   (func $target (param i32) (result i32)
//     local.get 0 i32.const 2 i32.mul)
//   (func (export "set_and_call") (param i32) (result i32)
//     i32.const 0 ref.func $target table.set 0
//     local.get 0 i32.const 0 call_indirect (type $t0)))
const lazy_ref_func_table_fixture_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x03, 0x03, 0x02, 0x00, 0x00, 0x04, 0x04, 0x01,
    0x70, 0x00, 0x01, 0x07, 0x10, 0x01, 0x0c, 0x73,
    0x65, 0x74, 0x5f, 0x61, 0x6e, 0x64, 0x5f, 0x63,
    0x61, 0x6c, 0x6c, 0x00, 0x01, 0x09, 0x05, 0x01,
    0x03, 0x00, 0x01, 0x00, 0x0a, 0x19, 0x02, 0x07,
    0x00, 0x20, 0x00, 0x41, 0x02, 0x6c, 0x0b, 0x0f,
    0x00, 0x41, 0x00, 0xd2, 0x00, 0x26, 0x00, 0x20,
    0x00, 0x41, 0x00, 0x11, 0x00, 0x00, 0x0b, 0x00,
    0x17, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x09,
    0x01, 0x00, 0x06, 0x74, 0x61, 0x72, 0x67, 0x65,
    0x74, 0x04, 0x05, 0x01, 0x00, 0x02, 0x74, 0x30,
};

fn instantiateLazyFixture(
    gpa: std.mem.Allocator,
    wasm_bytes: []const u8,
) !struct {
    module: *aot_loader_mod.AotModule,
    inst: *aot_runtime_mod.AotInstance,
    driver: *component_aot_compile.LazyCompileDriver,
    lazy_out: component_aot_compile.LazyJitOut,
} {
    var lazy_out: component_aot_compile.LazyJitOut = .{};
    const cwasm = try component_aot_compile.compileCoreWasmCached(
        gpa,
        wasm_bytes,
        .{ .lazy_jit = true },
        .{ .lazy_jit_out = &lazy_out },
    );
    defer gpa.free(cwasm);

    // `instantiate()` keeps a borrowed `*AotModule` on the instance, so the
    // helper must give it storage that outlives this stack frame.
    const module = try gpa.create(aot_loader_mod.AotModule);
    errdefer gpa.destroy(module);
    module.* = try aot_loader_mod.load(cwasm, gpa);
    errdefer aot_loader_mod.unload(module, gpa);

    const inst = try aot_runtime_mod.instantiate(module, gpa);
    errdefer aot_runtime_mod.destroy(inst);

    const driver = try component_aot_compile.setupLazyJit(inst, lazy_out, gpa);
    errdefer driver.deinit();

    try aot_runtime_mod.mapCodeExecutable(inst);

    return .{
        .module = module,
        .inst = inst,
        .driver = driver,
        .lazy_out = lazy_out,
    };
}

test "#888 lazy-JIT: call_indirect compiles through a stable trampoline" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !can_exec_aot) return error.SkipZigTest;
    // The native trampoline mechanism is x86_64-only (`supportsLazyTrampolineFuncType`).
    if (comptime builtin.cpu.arch != .x86_64) return error.SkipZigTest;

    const gpa = std.testing.allocator;

    var fixture = try instantiateLazyFixture(gpa, &lazy_call_indirect_fixture_wasm);
    defer {
        aot_loader_mod.unload(fixture.module, gpa);
        gpa.destroy(fixture.module);
    }
    defer fixture.driver.deinit();
    defer aot_runtime_mod.destroy(fixture.inst);

    try std.testing.expectEqual(@as(usize, 1), fixture.lazy_out.lazy_local_indices.len);
    try std.testing.expectEqual(@as(u32, 0), fixture.lazy_out.lazy_local_indices[0]);
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, fixture.inst.lazy_jit.slotState(0));

    const target_funcidx: usize = fixture.module.import_function_count;
    const stub_ptr = fixture.inst.funcptrs[target_funcidx];
    try std.testing.expect(stub_ptr != 0);
    try std.testing.expectEqual(stub_ptr, fixture.inst.func_table[0]);

    var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;
    const caller_idx = aot_runtime_mod.findExportFunc(fixture.inst, "call_indirect") orelse return error.ExportNotFound;

    const first = try aot_runtime_mod.callFuncScalar(
        fixture.inst,
        caller_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 41 }},
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 42), first[0].i32);
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.ready, fixture.inst.lazy_jit.slotState(0));
    try std.testing.expect(fixture.inst.lazy_jit.compiled[0] != null);
    try std.testing.expectEqual(stub_ptr, fixture.inst.funcptrs[target_funcidx]);
    try std.testing.expectEqual(stub_ptr, fixture.inst.func_table[0]);

    const second = try aot_runtime_mod.callFuncScalar(
        fixture.inst,
        caller_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 7 }},
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 8), second[0].i32);
    try std.testing.expectEqual(stub_ptr, fixture.inst.funcptrs[target_funcidx]);
}

test "#888 lazy-JIT: ref.func + table.set reaches a lazy target through the same trampoline" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !can_exec_aot) return error.SkipZigTest;
    // The native trampoline mechanism is x86_64-only (`supportsLazyTrampolineFuncType`).
    if (comptime builtin.cpu.arch != .x86_64) return error.SkipZigTest;

    const gpa = std.testing.allocator;

    var fixture = try instantiateLazyFixture(gpa, &lazy_ref_func_table_fixture_wasm);
    defer {
        aot_loader_mod.unload(fixture.module, gpa);
        gpa.destroy(fixture.module);
    }
    defer fixture.driver.deinit();
    defer aot_runtime_mod.destroy(fixture.inst);

    try std.testing.expectEqual(@as(usize, 1), fixture.lazy_out.lazy_local_indices.len);
    try std.testing.expectEqual(@as(u32, 0), fixture.lazy_out.lazy_local_indices[0]);

    const target_funcidx: usize = fixture.module.import_function_count;
    const stub_ptr = fixture.inst.funcptrs[target_funcidx];
    try std.testing.expect(stub_ptr != 0);

    var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;
    const caller_idx = aot_runtime_mod.findExportFunc(fixture.inst, "set_and_call") orelse return error.ExportNotFound;

    const result = try aot_runtime_mod.callFuncScalar(
        fixture.inst,
        caller_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 21 }},
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 42), result[0].i32);
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.ready, fixture.inst.lazy_jit.slotState(0));
    try std.testing.expectEqual(stub_ptr, fixture.inst.funcptrs[target_funcidx]);
    try std.testing.expectEqual(stub_ptr, fixture.inst.func_table[0]);
    try std.testing.expectEqual(
        fixture.inst.func_sig_ids[target_funcidx],
        fixture.inst.tables[0].type_backing[0],
    );
}

// (module
//   (type $t (func (param i32) (result i32)))
//   (import "env" "missing" (func $missing (type $t)))
//   (table 1 funcref)
//   (elem declare func $missing)
//   (func (export "direct") (type $t) (call $missing (local.get 0)))
//   (func (export "table") (type $t)
//     (table.set (i32.const 0) (ref.func $missing))
//     (call_indirect (type $t) (local.get 0) (i32.const 0)))
//   (func (export "outer") (type $t) (call 1 (local.get 0))))
const lazy_unresolved_import_wasm = "\x00asm\x01\x00\x00\x00\x01\x06\x01\x60\x01\x7f\x01\x7f" ++
    "\x02\x0f\x01\x03env\x07missing\x00\x00" ++ "\x03\x04\x03\x00\x00\x00" ++ "\x04\x04\x01\x70\x00\x01" ++
    "\x07\x1a\x03\x06direct\x00\x01\x05table\x00\x02\x05outer\x00\x03" ++ "\x09\x05\x01\x03\x00\x01\x00" ++
    "\x0a\x1f\x03\x06\x00\x20\x00\x10\x00\x0b\x0f\x00\x41\x00\xd2\x00\x26\x00\x20\x00\x41\x00\x11\x00\x00\x0b\x06\x00\x20\x00\x10\x01\x0b";

test "lazy-JIT: a call of an unresolved import traps" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    var fixture = try instantiateLazyFixture(gpa, lazy_unresolved_import_wasm);
    defer {
        aot_loader_mod.unload(fixture.module, gpa);
        gpa.destroy(fixture.module);
    }
    defer fixture.driver.deinit();
    defer aot_runtime_mod.destroy(fixture.inst);

    // arm64 only defers functions that call nothing, and there is none here.
    if (builtin.cpu.arch == .x86_64) try std.testing.expect(fixture.lazy_out.lazy_local_indices.len > 0);
    aot_runtime_mod.ensurePosixTrapHandlerInstalled();
    for ([_][]const u8{ "direct", "table", "outer" }) |name| {
        errdefer std.debug.print("{s}\n", .{name});
        try std.testing.expectError(error.WasmTrap, callI32(fixture.inst, aot_runtime_mod.findExportFunc(fixture.inst, name).?, 7));
        try std.testing.expectEqual(.unresolved_import, aot_runtime_mod.lastTrapReason(fixture.inst));
    }
}

test "#862 lazy-JIT spike: leaf functions are deferred and compile correctly on first call" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !can_exec_aot) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    var fixture = try setupLazyFixtureInstance(gpa);
    defer fixture.deinit();

    // #887 changed the deferred-function codegen path from a zero-byte
    // placeholder to a small stable entry stub, so the emitted `.cwasm`'s
    // text section is no longer literally empty -- it just contains stubs
    // instead of the 3 functions' real bodies. The `SlotState` assertions
    // below (each function starts `.pending`, and `never_called`'s slot
    // stays `.pending` even after `add1`/`mul2` are called) are the actual
    // proof that real codegen was deferred, not this text-section check.
    try std.testing.expect(fixture.module.text_section != null);

    // All 3 functions are leaf + uncalled + the module has no element
    // segments, so all 3 should be lazy-eligible and start pending.
    try std.testing.expectEqual(@as(usize, 3), fixture.driver.lazy_out.lazy_local_indices.len);
    try std.testing.expectEqual(@as(usize, 3), countLazySlotsInState(fixture.inst, .pending));

    const add1_local_idx = fixture.add1_idx - fixture.inst.module.import_function_count;
    const mul2_local_idx = fixture.mul2_idx - fixture.inst.module.import_function_count;

    var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;

    // First call to add1: compiles on demand, returns the correct result.
    const add1_results = try aot_runtime_mod.callFuncScalar(
        fixture.inst,
        fixture.add1_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 41 }},
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 42), add1_results[0].i32);

    // First call to mul2: compiles on demand, returns the correct result.
    const mul2_results = try aot_runtime_mod.callFuncScalar(
        fixture.inst,
        fixture.mul2_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 21 }},
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 42), mul2_results[0].i32);

    // add1 and mul2's local indices are no longer pending; whichever
    // local index corresponds to `never_called` (the one we never
    // invoked) must still be pending -- proving its compilation was
    // genuinely skipped, not merely done in a different order.
    try std.testing.expectEqual(@as(usize, 1), countLazySlotsInState(fixture.inst, .pending));
    try std.testing.expectEqual(
        aot_runtime_mod.LazyJitState.SlotState.ready,
        fixture.inst.lazy_jit.slotState(@intCast(add1_local_idx)),
    );
    try std.testing.expectEqual(
        aot_runtime_mod.LazyJitState.SlotState.ready,
        fixture.inst.lazy_jit.slotState(@intCast(mul2_local_idx)),
    );

    // Second call to add1 must reuse the already-compiled code (not
    // recompile) -- verified indirectly: the slot stays `.ready` and
    // the result is still correct.
    const add1_again = try aot_runtime_mod.callFuncScalar(
        fixture.inst,
        fixture.add1_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 99 }},
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 100), add1_again[0].i32);
    try std.testing.expectEqual(
        aot_runtime_mod.LazyJitState.SlotState.ready,
        fixture.inst.lazy_jit.slotState(@intCast(add1_local_idx)),
    );
}

test "#894 lazy-JIT: concurrent first calls to the same lazy export compile exactly once" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !can_exec_aot) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    var fixture = try setupLazyFixtureInstance(gpa);
    defer fixture.deinit();

    const add1_local_idx = fixture.add1_idx - fixture.inst.module.import_function_count;
    var tracked = TrackedCompileFn{
        .inner_ctx = fixture.inst.lazy_jit.compile_ctx.?,
        .inner_fn = fixture.inst.lazy_jit.compile_fn.?,
        .tracked_local_idx = add1_local_idx,
        .delay_ns = 1_000_000,
    };
    fixture.inst.lazy_jit.compile_ctx = &tracked;
    fixture.inst.lazy_jit.compile_fn = &TrackedCompileFn.compileFn;

    var barrier = SpinBarrier{};
    var contexts: [ThreadCount]LazyCallThreadCtx = undefined;
    var results: [ThreadCount]LazyCallThreadResult = @splat(.{});
    var threads: [ThreadCount]std.Thread = undefined;

    for (0..ThreadCount) |i| {
        contexts[i] = .{
            .inst = fixture.inst,
            .func_idx = fixture.add1_idx,
            .input = @intCast(i * 100),
            .barrier = &barrier,
        };
        threads[i] = try std.Thread.spawn(.{}, callLazyExportThread, .{ &contexts[i], &results[i] });
    }
    for (threads) |t| t.join();

    for (results, 0..) |r, i| {
        if (r.err_name.len > 0) {
            std.debug.print("thread {d} failed: {s}\n", .{ i, r.err_name });
        }
        try std.testing.expect(r.ok);
        try std.testing.expectEqual(r.want, r.got);
    }

    try std.testing.expectEqual(@as(u32, 1), tracked.tracked_entries.load(.acquire));
    try std.testing.expectEqual(
        aot_runtime_mod.LazyJitState.SlotState.ready,
        fixture.inst.lazy_jit.slotState(@intCast(add1_local_idx)),
    );
    try std.testing.expectEqual(@as(usize, 2), countLazySlotsInState(fixture.inst, .pending));

    var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;
    const mul2_results = try aot_runtime_mod.callFuncScalar(
        fixture.inst,
        fixture.mul2_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 21 }},
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 42), mul2_results[0].i32);
    try std.testing.expectEqual(@as(usize, 1), countLazySlotsInState(fixture.inst, .pending));
}

test "#894 lazy-JIT: failed contended compile resets the slot to pending so a waiter can retry" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !can_exec_aot) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    var fixture = try setupLazyFixtureInstance(gpa);
    defer fixture.deinit();

    const add1_local_idx = fixture.add1_idx - fixture.inst.module.import_function_count;
    var tracked = TrackedCompileFn{
        .inner_ctx = fixture.inst.lazy_jit.compile_ctx.?,
        .inner_fn = fixture.inst.lazy_jit.compile_fn.?,
        .tracked_local_idx = add1_local_idx,
        .fail_first_attempt = true,
        .delay_ns = 1_000_000,
    };
    fixture.inst.lazy_jit.compile_ctx = &tracked;
    fixture.inst.lazy_jit.compile_fn = &TrackedCompileFn.compileFn;

    var barrier = SpinBarrier{};
    var contexts: [ThreadCount]LazyCallThreadCtx = undefined;
    var results: [ThreadCount]LazyCallThreadResult = @splat(.{});
    var threads: [ThreadCount]std.Thread = undefined;

    for (0..ThreadCount) |i| {
        contexts[i] = .{
            .inst = fixture.inst,
            .func_idx = fixture.add1_idx,
            .input = @intCast(i * 10),
            .barrier = &barrier,
        };
        threads[i] = try std.Thread.spawn(.{}, callLazyExportThread, .{ &contexts[i], &results[i] });
    }
    for (threads) |t| t.join();

    var ok_count: usize = 0;
    var code_mapping_failed_count: usize = 0;
    for (results, 0..) |r, i| {
        if (r.ok) {
            ok_count += 1;
            try std.testing.expectEqual(r.want, r.got);
            continue;
        }
        if (std.mem.eql(u8, r.err_name, "CodeMappingFailed")) {
            code_mapping_failed_count += 1;
            continue;
        }
        std.debug.print("thread {d} failed unexpectedly: {s}\n", .{ i, r.err_name });
        return error.UnexpectedThreadFailure;
    }

    try std.testing.expectEqual(@as(usize, ThreadCount - 1), ok_count);
    try std.testing.expectEqual(@as(usize, 1), code_mapping_failed_count);
    try std.testing.expectEqual(@as(u32, 2), tracked.tracked_entries.load(.acquire));
    try std.testing.expectEqual(
        aot_runtime_mod.LazyJitState.SlotState.ready,
        fixture.inst.lazy_jit.slotState(@intCast(add1_local_idx)),
    );

    var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;
    const add1_again = try aot_runtime_mod.callFuncScalar(
        fixture.inst,
        fixture.add1_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 99 }},
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 100), add1_again[0].i32);
    try std.testing.expectEqual(@as(u32, 2), tracked.tracked_entries.load(.acquire));
}

test "#891 lazy-JIT: deferred mappings are tracked by JitCodeCache" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !can_exec_aot) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    const baseline_bytes = aot_runtime_mod.JitCodeCache.residentBytes();
    const baseline_count = aot_runtime_mod.JitCodeCache.mappingCount();

    {
        var fixture = try setupLazyFixtureInstance(gpa);
        defer fixture.deinit();

        const inst = fixture.inst;
        const add1_idx = fixture.add1_idx;
        const local_idx = add1_idx - inst.module.import_function_count;

        try std.testing.expectEqual(baseline_count, aot_runtime_mod.JitCodeCache.mappingCount());
        try std.testing.expectEqual(baseline_bytes, aot_runtime_mod.JitCodeCache.residentBytes());

        var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;
        const add1_results = try aot_runtime_mod.callFuncScalar(
            inst,
            add1_idx,
            &.{.i32},
            &.{.i32},
            &.{.{ .i32 = 41 }},
            &results_buf,
        );
        try std.testing.expectEqual(@as(i32, 42), add1_results[0].i32);

        const compiled = inst.lazy_jit.compiled[local_idx] orelse return error.FunctionNotFound;
        try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.ready, inst.lazy_jit.slotState(local_idx));
        try std.testing.expectEqual(baseline_count + 1, aot_runtime_mod.JitCodeCache.mappingCount());
        try std.testing.expectEqual(baseline_bytes + compiled.size, aot_runtime_mod.JitCodeCache.residentBytes());

        const add1_again = try aot_runtime_mod.callFuncScalar(
            inst,
            add1_idx,
            &.{.i32},
            &.{.i32},
            &.{.{ .i32 = 99 }},
            &results_buf,
        );
        try std.testing.expectEqual(@as(i32, 100), add1_again[0].i32);
        try std.testing.expectEqual(baseline_count + 1, aot_runtime_mod.JitCodeCache.mappingCount());
        try std.testing.expectEqual(baseline_bytes + compiled.size, aot_runtime_mod.JitCodeCache.residentBytes());
    }

    try std.testing.expectEqual(baseline_count, aot_runtime_mod.JitCodeCache.mappingCount());
    try std.testing.expectEqual(baseline_bytes, aot_runtime_mod.JitCodeCache.residentBytes());
}

test "#891 lazy-JIT: deferred mappings honor JitCodeCache budgets" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !can_exec_aot) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    const baseline_bytes = aot_runtime_mod.JitCodeCache.residentBytes();
    const baseline_count = aot_runtime_mod.JitCodeCache.mappingCount();
    const previous_budget = aot_runtime_mod.JitCodeCache.budget_bytes;

    const compiled_size = blk: {
        var fixture = try setupLazyFixtureInstance(gpa);
        defer fixture.deinit();

        const inst = fixture.inst;
        const add1_idx = fixture.add1_idx;
        const local_idx = add1_idx - inst.module.import_function_count;
        var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;

        const add1_results = try aot_runtime_mod.callFuncScalar(
            inst,
            add1_idx,
            &.{.i32},
            &.{.i32},
            &.{.{ .i32 = 41 }},
            &results_buf,
        );
        try std.testing.expectEqual(@as(i32, 42), add1_results[0].i32);

        const compiled = inst.lazy_jit.compiled[local_idx] orelse return error.FunctionNotFound;
        break :blk compiled.size;
    };

    try std.testing.expectEqual(baseline_count, aot_runtime_mod.JitCodeCache.mappingCount());
    try std.testing.expectEqual(baseline_bytes, aot_runtime_mod.JitCodeCache.residentBytes());

    const reject_budget = baseline_bytes + compiled_size - 1;
    try std.testing.expect(reject_budget != 0);
    aot_runtime_mod.JitCodeCache.budget_bytes = reject_budget;
    defer aot_runtime_mod.JitCodeCache.budget_bytes = previous_budget;

    {
        var fixture = try setupLazyFixtureInstance(gpa);
        defer fixture.deinit();

        const inst = fixture.inst;
        const add1_idx = fixture.add1_idx;
        const local_idx = add1_idx - inst.module.import_function_count;
        const before_bytes = aot_runtime_mod.JitCodeCache.residentBytes();
        const before_count = aot_runtime_mod.JitCodeCache.mappingCount();
        var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;

        try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(local_idx));
        try std.testing.expect(inst.lazy_jit.compiled[local_idx] == null);
        try std.testing.expectError(
            error.CodeBudgetExceeded,
            aot_runtime_mod.callFuncScalar(
                inst,
                add1_idx,
                &.{.i32},
                &.{.i32},
                &.{.{ .i32 = 41 }},
                &results_buf,
            ),
        );
        try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(local_idx));
        try std.testing.expect(inst.lazy_jit.compiled[local_idx] == null);
        try std.testing.expectEqual(before_count, aot_runtime_mod.JitCodeCache.mappingCount());
        try std.testing.expectEqual(before_bytes, aot_runtime_mod.JitCodeCache.residentBytes());
    }

    try std.testing.expectEqual(baseline_count, aot_runtime_mod.JitCodeCache.mappingCount());
    try std.testing.expectEqual(baseline_bytes, aot_runtime_mod.JitCodeCache.residentBytes());
}

// 200 leaf functions (each `fN(x) = x + N`), no calls, no tables — a
// stand-in for "a module where most functions are never called".
// Generated via: wasm-tools parse lazy_bench.wat -o lazy_bench_fixture.wasm
const lazy_bench_wasm = @embedFile("lazy_bench_fixture_wasm");

test "#862 lazy-JIT spike: deferring 200 eligible leaf functions leaves zero eager code" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !can_exec_aot) return error.SkipZigTest;

    const gpa = std.testing.allocator;

    // Eager: compile every function.
    const eager_start = nowNs();
    const eager_cwasm = try component_aot_compile.compileCoreWasmCached(
        gpa,
        lazy_bench_wasm,
        .{},
        .{},
    );
    defer gpa.free(eager_cwasm);
    const eager_ns = nowNs() - eager_start;

    // Lazy: defer every eligible (leaf + uncalled) function -- with no
    // calls between any of these 200 functions and no tables, all 200
    // qualify.
    var lazy_out: component_aot_compile.LazyJitOut = .{};
    const lazy_start = nowNs();
    const lazy_cwasm = try component_aot_compile.compileCoreWasmCached(
        gpa,
        lazy_bench_wasm,
        .{ .lazy_jit = true },
        .{ .lazy_jit_out = &lazy_out },
    );
    defer gpa.free(lazy_cwasm);
    const lazy_ns = nowNs() - lazy_start;
    defer lazy_out.ir_module.deinit();
    defer gpa.free(lazy_out.lazy_local_indices);
    defer if (lazy_out.needs_trampoline.len > 0) gpa.free(lazy_out.needs_trampoline);

    std.debug.print(
        "[#862] 200-leaf-fn module compileCoreWasmCached: eager={d}us lazy={d}us ({d} functions deferred)\n",
        .{ eager_ns / 1000, lazy_ns / 1000, lazy_out.lazy_local_indices.len },
    );

    try std.testing.expectEqual(@as(usize, 200), lazy_out.lazy_local_indices.len);

    var eager_module = try aot_loader_mod.load(eager_cwasm, gpa);
    defer aot_loader_mod.unload(&eager_module, gpa);
    var lazy_module = try aot_loader_mod.load(lazy_cwasm, gpa);
    defer aot_loader_mod.unload(&lazy_module, gpa);

    try std.testing.expect(eager_module.text_section != null and eager_module.text_section.?.len > 0);
    // This fixture has no direct calls, tables, or ref.func uses. Its lazy
    // functions therefore need neither entry stubs nor trampolines: their
    // bodies (and all eager text) must remain deferred until a host call.
    try std.testing.expect(lazy_module.text_section != null);
    try std.testing.expectEqual(@as(usize, 0), lazy_module.text_section.?.len);
    try std.testing.expect(lazy_module.text_section.?.len < eager_module.text_section.?.len);

    // Keep the original loose timing guard on the backend where this
    // microbenchmark was introduced and measured (#862). On aarch64 the
    // correctness/deferral assertions above are the stable contract for
    // these deliberately tiny functions; wall-clock deltas can be neutral
    // or slightly negative depending on host/backend mix and machine load.
    if (comptime builtin.cpu.arch == .x86_64) {
        try std.testing.expect(lazy_ns <= eager_ns);
    }
}

// Generated via:
//   wasm-tools parse lazy_fixture.wat -o lazy_fixture.wasm
// (module
//   (func $add1 (export "add1") (param i32) (result i32)
//     local.get 0 i32.const 1 i32.add)
//   (func $phi_local (export "phi_local") (param i32) (param i32) (result i32)
//     (local i32)
//     local.get 1
//     if
//       local.get 0 i32.const 1 i32.add local.set 2
//     else
//       local.get 0 i32.const 2 i32.add local.set 2
//     end
//     local.get 2)
//   (func $mul2 (export "mul2") (param i32) (result i32)
//     local.get 0 i32.const 2 i32.mul)
//   (func $never_called (export "never_called") (param i32) (result i32)
//     local.get 0 i32.const 1 i32.sub))
const lazy_phi_fixture_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0c, 0x02, 0x60,
    0x01, 0x7f, 0x01, 0x7f, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, 0x03, 0x05,
    0x04, 0x00, 0x01, 0x00, 0x00, 0x07, 0x2a, 0x04, 0x04, 0x61, 0x64, 0x64,
    0x31, 0x00, 0x00, 0x09, 0x70, 0x68, 0x69, 0x5f, 0x6c, 0x6f, 0x63, 0x61,
    0x6c, 0x00, 0x01, 0x04, 0x6d, 0x75, 0x6c, 0x32, 0x00, 0x02, 0x0c, 0x6e,
    0x65, 0x76, 0x65, 0x72, 0x5f, 0x63, 0x61, 0x6c, 0x6c, 0x65, 0x64, 0x00,
    0x03, 0x0a, 0x34, 0x04, 0x07, 0x00, 0x20, 0x00, 0x41, 0x01, 0x6a, 0x0b,
    0x1a, 0x01, 0x01, 0x7f, 0x20, 0x01, 0x04, 0x40, 0x20, 0x00, 0x41, 0x01,
    0x6a, 0x21, 0x02, 0x05, 0x20, 0x00, 0x41, 0x02, 0x6a, 0x21, 0x02, 0x0b,
    0x20, 0x02, 0x0b, 0x07, 0x00, 0x20, 0x00, 0x41, 0x02, 0x6c, 0x0b, 0x07,
    0x00, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x0b, 0x00, 0x2d, 0x04, 0x6e, 0x61,
    0x6d, 0x65, 0x01, 0x26, 0x04, 0x00, 0x04, 0x61, 0x64, 0x64, 0x31, 0x01,
    0x09, 0x70, 0x68, 0x69, 0x5f, 0x6c, 0x6f, 0x63, 0x61, 0x6c, 0x02, 0x04,
    0x6d, 0x75, 0x6c, 0x32, 0x03, 0x0c, 0x6e, 0x65, 0x76, 0x65, 0x72, 0x5f,
    0x63, 0x61, 0x6c, 0x6c, 0x65, 0x64,
};

fn deinitLazyOut892(allocator: std.mem.Allocator, out: *component_aot_compile.LazyJitOut) void {
    out.ir_module.deinit();
    allocator.free(out.lazy_local_indices);
    if (out.needs_trampoline.len > 0) allocator.free(out.needs_trampoline);
    out.* = .{};
}

fn measureCompileMinNs(
    allocator: std.mem.Allocator,
    wasm_bytes: []const u8,
    opts: component_aot_compile.PrecompileOptions,
) !struct { ns: u64, deferred: usize } {
    var best_ns: u64 = std.math.maxInt(u64);
    var deferred: usize = 0;

    var iter: usize = 0;
    while (iter < 3) : (iter += 1) {
        if (opts.lazy_jit) {
            var lazy_out: component_aot_compile.LazyJitOut = .{};
            const start_ns = nowNs();
            const cwasm = try component_aot_compile.compileCoreWasmCached(
                allocator,
                wasm_bytes,
                opts,
                .{ .lazy_jit_out = &lazy_out },
            );
            const elapsed_ns = nowNs() - start_ns;
            if (elapsed_ns < best_ns) best_ns = elapsed_ns;
            deferred = lazy_out.lazy_local_indices.len;
            allocator.free(cwasm);
            deinitLazyOut892(allocator, &lazy_out);
        } else {
            const start_ns = nowNs();
            const cwasm = try component_aot_compile.compileCoreWasmCached(allocator, wasm_bytes, opts, .{});
            const elapsed_ns = nowNs() - start_ns;
            if (elapsed_ns < best_ns) best_ns = elapsed_ns;
            allocator.free(cwasm);
        }
    }

    return .{ .ns = best_ns, .deferred = deferred };
}

const PassProbe = struct {
    eager_counts: [4]usize = @as([4]usize, @splat(0)),

    fn callback(ctx: *anyopaque, info: passes.DumpInfo) !void {
        if (std.mem.eql(u8, info.pass_name, "inlineSmallFunctions")) return;
        const self: *PassProbe = @ptrCast(@alignCast(ctx));
        if (info.func_index < self.eager_counts.len) {
            self.eager_counts[info.func_index] += 1;
        }
    }
};

test "#892 lazy-JIT: eager pipeline skips lazy functions and helper replays it later" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();

    const module = try core_loader_mod.load(&lazy_phi_fixture_wasm, arena.allocator());
    var ir_module = try frontend_mod.lowerModule(&module, gpa);
    defer ir_module.deinit();

    var eligibility = try lazy_jit.findLazyEligibleFunctions(&module, &ir_module, .x86_64, gpa);
    defer eligibility.deinit(gpa);
    const lazy_skip = eligibility.eligible;
    try std.testing.expectEqual(@as(usize, 4), lazy_skip.len);
    for (lazy_skip) |skip| try std.testing.expect(skip);

    var eager_probe = PassProbe{};
    _ = try passes.runPassesWithOptions(
        &ir_module,
        passes.passesForPreset(.x86_64, .full),
        gpa,
        .{
            .lazy_skip = lazy_skip,
            .dump_hook = .{ .ctx = &eager_probe, .callback = PassProbe.callback },
        },
    );
    for (eager_probe.eager_counts) |count| {
        try std.testing.expectEqual(@as(usize, 0), count);
    }

    var replay_probe = PassProbe{};
    _ = try passes.runFunctionPassesWithOptions(
        &ir_module.functions.items[1],
        1,
        ir_module.import_count,
        passes.passesForPreset(.x86_64, .full),
        gpa,
        .{
            .lazy_skip = lazy_skip,
            .dump_hook = .{ .ctx = &replay_probe, .callback = PassProbe.callback },
        },
    );
    try std.testing.expect(replay_probe.eager_counts[1] > 0);
    try std.testing.expectEqual(@as(usize, 0), replay_probe.eager_counts[0]);
    try std.testing.expectEqual(@as(usize, 0), replay_probe.eager_counts[2]);
    try std.testing.expectEqual(@as(usize, 0), replay_probe.eager_counts[3]);
}

test "#892 lazy-JIT: deferred functions compile correctly on first call after skipped eager passes" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !can_exec_aot) return error.SkipZigTest;
    // The `via_funcptrs` non-leaf stub path and trampoline mechanism are
    // x86_64-only; keep this x86_64-scoped like #892's own tests were.
    if (comptime builtin.cpu.arch != .x86_64) return error.SkipZigTest;

    const gpa = std.testing.allocator;

    var lazy_out: component_aot_compile.LazyJitOut = .{};
    const cwasm = try component_aot_compile.compileCoreWasmCached(
        gpa,
        &lazy_phi_fixture_wasm,
        .{ .lazy_jit = true },
        .{ .lazy_jit_out = &lazy_out },
    );
    defer gpa.free(cwasm);
    var lazy_out_owned_by_driver = false;
    defer if (!lazy_out_owned_by_driver) deinitLazyOut892(gpa, &lazy_out);

    // All 4 functions are leaf + uncalled + the module has no element
    // segments, so all 4 should be lazy-eligible.
    try std.testing.expectEqual(@as(usize, 4), lazy_out.lazy_local_indices.len);
    try std.testing.expect(!lazy_out.eager_passes_ran_for_lazy);

    var module = try aot_loader_mod.load(cwasm, gpa);
    defer aot_loader_mod.unload(&module, gpa);

    const inst = try aot_runtime_mod.instantiate(&module, gpa);
    defer aot_runtime_mod.destroy(inst);
    try aot_runtime_mod.mapCodeExecutable(inst);

    const driver = try component_aot_compile.setupLazyJit(inst, lazy_out, gpa);
    lazy_out_owned_by_driver = true;
    defer driver.deinit();

    // Every function starts pending.
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(0));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(1));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(2));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(3));

    const add1_idx = aot_runtime_mod.findExportFunc(inst, "add1") orelse return error.ExportNotFound;
    const phi_local_idx = aot_runtime_mod.findExportFunc(inst, "phi_local") orelse return error.ExportNotFound;
    const mul2_idx = aot_runtime_mod.findExportFunc(inst, "mul2") orelse return error.ExportNotFound;

    var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;

    // First call to add1: compiles on demand, returns the correct result.
    const add1_results = try aot_runtime_mod.callFuncScalar(
        inst,
        add1_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 41 }},
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 42), add1_results[0].i32);

    // First call to phi_local: compiles on demand after the deferred
    // per-function IR pipeline runs, then executes the branchy/local-heavy
    // function correctly.
    const phi_local_true = try aot_runtime_mod.callFuncScalar(
        inst,
        phi_local_idx,
        &.{ .i32, .i32 },
        &.{.i32},
        &.{ .{ .i32 = 40 }, .{ .i32 = 1 } },
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 41), phi_local_true[0].i32);

    // First call to mul2: compiles on demand, returns the correct result.
    const mul2_results = try aot_runtime_mod.callFuncScalar(
        inst,
        mul2_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 21 }},
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 42), mul2_results[0].i32);

    // Second call to phi_local must reuse the already-compiled code and
    // still take the other branch correctly.
    const phi_local_false = try aot_runtime_mod.callFuncScalar(
        inst,
        phi_local_idx,
        &.{ .i32, .i32 },
        &.{.i32},
        &.{ .{ .i32 = 40 }, .{ .i32 = 0 } },
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 42), phi_local_false[0].i32);

    // add1, phi_local, and mul2 are no longer pending; whichever local
    // index corresponds to `never_called` (the one we never invoked) must
    // still be pending -- proving its compilation was genuinely skipped,
    // not merely done in a different order.
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.ready, inst.lazy_jit.slotState(0));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.ready, inst.lazy_jit.slotState(1));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.ready, inst.lazy_jit.slotState(2));
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(3));

    // Second call to add1 must reuse the already-compiled code (not
    // recompile) -- verified indirectly: the slot stays `.ready` and the
    // result is still correct.
    const add1_again = try aot_runtime_mod.callFuncScalar(
        inst,
        add1_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 99 }},
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 100), add1_again[0].i32);
}

test "#892 lazy-JIT: skipping passes plus codegen beats codegen-only lazy compile" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !can_exec_aot) return error.SkipZigTest;

    const gpa = std.testing.allocator;

    // Take the minimum of 3 runs per mode to dampen clock noise on this
    // intentionally timing-based regression guard.
    const lazy_codegen_only = try measureCompileMinNs(gpa, lazy_bench_wasm, .{
        .lazy_jit = true,
        .lazy_defer_passes = false,
    });
    const lazy_skip_passes = try measureCompileMinNs(gpa, lazy_bench_wasm, .{
        .lazy_jit = true,
        .lazy_defer_passes = true,
    });
    // Use u128 so doubling a clock value is safe even if a pathological
    // runner delay makes the u64 nanosecond measurement very large.
    const max_skip_passes_ns: u128 = @as(u128, lazy_codegen_only.ns) / 2;

    std.debug.print(
        "[#892] 200-leaf-fn compileCoreWasmCached (best-of-3): lazy_codegen_only={d}us lazy_skip_passes={d}us (max={d}us; {d} functions deferred)\n",
        .{
            lazy_codegen_only.ns / 1000,
            lazy_skip_passes.ns / 1000,
            max_skip_passes_ns / 1000,
            lazy_skip_passes.deferred,
        },
    );

    try std.testing.expectEqual(@as(usize, 200), lazy_codegen_only.deferred);
    try std.testing.expectEqual(@as(usize, 200), lazy_skip_passes.deferred);
    // This is the behavior #892 introduced: after both modes defer the same
    // 200 functions, deferring their pass pipeline must retain a meaningful
    // initial-compile benefit over deferring codegen alone. Require a 2x
    // benefit rather than comparing the latter to the adjacent eager run:
    // that unrelated ordering was sensitive to runner load, while observed
    // x86_64 and ARM64 results are tens of times faster than this bound.
    try std.testing.expect(@as(u128, lazy_skip_passes.ns) <= max_skip_passes_ns);
}

// Loop + diamond-phi leaf fixture whose loop-carried phis cannot be eliminated
// by tail duplication, so `coalescePhiLocalsToParallelCopy` always emits
// `parallel_copy` instructions on both x86_64 and aarch64.
const lazy_phi_loop_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x03, 0x02, 0x01, 0x00, 0x07, 0x0c, 0x01, 0x08,
    's',  'u',  'm',  '_',  'l',  'o',  'o',  'p',
    0x00, 0x00, 0x0a, 0x3b, 0x01, 0x39, 0x01, 0x02,
    0x7f, 0x02, 0x40, 0x03, 0x40, 0x20, 0x01, 0x20,
    0x00, 0x4e, 0x0d, 0x01, 0x20, 0x01, 0x41, 0x01,
    0x71, 0x04, 0x40, 0x20, 0x02, 0x20, 0x01, 0x41,
    0x03, 0x6c, 0x6a, 0x21, 0x02, 0x05, 0x20, 0x02,
    0x20, 0x01, 0x41, 0x07, 0x6a, 0x73, 0x21, 0x02,
    0x0b, 0x20, 0x01, 0x41, 0x01, 0x6a, 0x21, 0x01,
    0x0c, 0x00, 0x0b, 0x0b, 0x20, 0x02, 0x0b,
};

fn referenceSumLoop1144(n: i32) i32 {
    var i: i32 = 0;
    var acc: i32 = 0;
    while (i < n) : (i +%= 1) {
        if ((i & 1) != 0) {
            acc = acc +% (i *% 3);
        } else {
            acc = acc ^ (i +% 7);
        }
    }
    return acc;
}

fn irFuncHasParallelCopy1144(func: *const wamr.ir.IrFunction) bool {
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.op == .parallel_copy) return true;
        }
    }
    return false;
}

test "#1144 lazy-JIT: deferred loop/phi function receives applyPostOptCodegenLowering on first call" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !can_exec_aot) return error.SkipZigTest;

    const gpa = std.testing.allocator;

    var lazy_out: component_aot_compile.LazyJitOut = .{};
    const cwasm = try component_aot_compile.compileCoreWasmCached(
        gpa,
        &lazy_phi_loop_wasm,
        .{
            .pass_preset = .full,
            .lazy_jit = true,
            .lazy_defer_passes = true,
        },
        .{ .lazy_jit_out = &lazy_out },
    );
    defer gpa.free(cwasm);
    var lazy_out_owned_by_driver = false;
    defer if (!lazy_out_owned_by_driver) deinitLazyOut892(gpa, &lazy_out);

    try std.testing.expect(!lazy_out.eager_passes_ran_for_lazy);
    try std.testing.expectEqual(@as(usize, 1), lazy_out.lazy_local_indices.len);
    try std.testing.expect(!irFuncHasParallelCopy1144(&lazy_out.ir_module.functions.items[0]));

    var module = try aot_loader_mod.load(cwasm, gpa);
    defer aot_loader_mod.unload(&module, gpa);

    const inst = try aot_runtime_mod.instantiate(&module, gpa);
    defer aot_runtime_mod.destroy(inst);
    try aot_runtime_mod.mapCodeExecutable(inst);

    const driver = try component_aot_compile.setupLazyJit(inst, lazy_out, gpa);
    lazy_out_owned_by_driver = true;
    defer driver.deinit();

    const sum_loop_idx = aot_runtime_mod.findExportFunc(inst, "sum_loop") orelse return error.ExportNotFound;
    var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;
    const res1 = try aot_runtime_mod.callFuncScalar(
        inst,
        sum_loop_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 100 }},
        &results_buf,
    );
    try std.testing.expectEqual(referenceSumLoop1144(100), res1[0].i32);
    try std.testing.expect(irFuncHasParallelCopy1144(&driver.lazy_out.ir_module.functions.items[0]));

    const res2 = try aot_runtime_mod.callFuncScalar(
        inst,
        sum_loop_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 25 }},
        &results_buf,
    );
    try std.testing.expectEqual(referenceSumLoop1144(25), res2[0].i32);
}

// Loop fixture with BOTH a coalesced scalar loop phi (`i`) and an uncoalesced
// loop phi (`acc`, rejected by the #820 lost-copy guard because the header's
// pre-overwrite `acc` remains live on the operand stack across the latch write
// and is returned at loop exit):
//   (module
//     (func $mixed_phi_loop (export "mixed_phi_loop") (param $n i32) (result i32)
//       (local $i i32) (local $acc i32)
//       (loop $next (result i32)
//         local.get 2
//         (if (i32.and (local.get 1) (i32.const 1))
//           (then (local.set 2 (i32.add (local.get 2) (i32.mul (local.get 1) (i32.const 3)))))
//           (else (local.set 2 (i32.xor (local.get 2) (i32.add (local.get 1) (i32.const 7))))))
//         (local.set 1 (i32.add (local.get 1) (i32.const 1)))
//         (br_if $next (i32.lt_s (local.get 1) (local.get 0))))))
const lazy_mixed_phi_loop_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x03, 0x02, 0x01, 0x00, 0x07, 0x12, 0x01, 0x0e,
    'm',  'i',  'x',  'e',  'd',  '_',  'p',  'h',
    'i',  '_',  'l',  'o',  'o',  'p',  0x00, 0x00,
    0x0a, 0x36, 0x01, 0x34, 0x01, 0x02, 0x7f, 0x03,
    0x7f, 0x20, 0x02, 0x20, 0x01, 0x41, 0x01, 0x71,
    0x04, 0x40, 0x20, 0x02, 0x20, 0x01, 0x41, 0x03,
    0x6c, 0x6a, 0x21, 0x02, 0x05, 0x20, 0x02, 0x20,
    0x01, 0x41, 0x07, 0x6a, 0x73, 0x21, 0x02, 0x0b,
    0x20, 0x01, 0x41, 0x01, 0x6a, 0x21, 0x01, 0x20,
    0x01, 0x20, 0x00, 0x48, 0x0d, 0x00, 0x0b, 0x0b,
};

fn referenceMixedPhiLoop1144(n: i32) i32 {
    var i: i32 = 0;
    var acc: i32 = 0;
    while (true) {
        const prev_acc = acc;
        if ((i & 1) != 0) {
            acc = acc +% (i *% 3);
        } else {
            acc = acc ^ (i +% 7);
        }
        i +%= 1;
        if (!(i < n)) return prev_acc;
    }
}

fn irFuncHasLocalGet1144(func: *const wamr.ir.IrFunction) bool {
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.op == .local_get) return true;
        }
    }
    return false;
}

test "#1144 lazy-JIT: compileFunctionBytes retry skips re-running passes on lowered parallel_copy IR (x86_64 and aarch64)" {
    const gpa = std.testing.allocator;

    for ([_]wamr.passes.TargetArch{ .x86_64, .aarch64 }) |target_arch| {
        var lazy_out: component_aot_compile.LazyJitOut = .{};
        const cwasm = try component_aot_compile.compileCoreWasmCached(
            gpa,
            &lazy_mixed_phi_loop_wasm,
            .{
                .target_arch = target_arch,
                .pass_preset = .full,
                .verify_mode = .after_each_pass,
                .lazy_jit = true,
                .lazy_defer_passes = true,
            },
            .{ .lazy_jit_out = &lazy_out },
        );
        defer gpa.free(cwasm);

        const driver = try component_aot_compile.LazyCompileDriver.init(lazy_out, gpa);
        defer driver.deinit();

        try std.testing.expectEqual(
            component_aot_compile.LazyCompileDriver.FuncPrepState.unstarted,
            driver.func_prep_states[0],
        );

        const first_code = try driver.compileFunctionBytes(0);
        defer gpa.free(first_code);

        // Confirm the lowered IR contains BOTH a coalesced parallel_copy AND a
        // remaining local_get (so re-running promoteLocalsToSSA + verifier on
        // retry would fail with VRegDefinedTwice or corrupt IR).
        try std.testing.expectEqual(
            component_aot_compile.LazyCompileDriver.FuncPrepState.prepared,
            driver.func_prep_states[0],
        );
        try std.testing.expect(irFuncHasParallelCopy1144(&driver.lazy_out.ir_module.functions.items[0]));
        try std.testing.expect(irFuncHasLocalGet1144(&driver.lazy_out.ir_module.functions.items[0]));

        // Second call simulates a retry after a post-IR failure (e.g.
        // CodeBudgetExceeded in mapTrackedExecutableCode): must succeed with
        // verifier enabled and emit byte-identical native code.
        const second_code = try driver.compileFunctionBytes(0);
        defer gpa.free(second_code);
        try std.testing.expectEqualSlices(u8, first_code, second_code);

        // A poisoned function (mid-pass/lowering failure) must reject retries.
        driver.func_prep_states[0] = .poisoned;
        try std.testing.expectError(error.CodeMappingFailed, driver.compileFunctionBytes(0));
    }
}

test "#1144 lazy-JIT: CodeBudgetExceeded retry compiles prepared loop/phi function cleanly" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !can_exec_aot) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    const previous_budget = aot_runtime_mod.JitCodeCache.budget_bytes;
    const baseline_bytes = aot_runtime_mod.JitCodeCache.residentBytes();
    const baseline_count = aot_runtime_mod.JitCodeCache.mappingCount();

    var lazy_out: component_aot_compile.LazyJitOut = .{};
    const cwasm = try component_aot_compile.compileCoreWasmCached(
        gpa,
        &lazy_mixed_phi_loop_wasm,
        .{
            .pass_preset = .full,
            .verify_mode = .after_each_pass,
            .lazy_jit = true,
            .lazy_defer_passes = true,
        },
        .{ .lazy_jit_out = &lazy_out },
    );
    defer gpa.free(cwasm);
    var lazy_out_owned_by_driver = false;
    defer if (!lazy_out_owned_by_driver) deinitLazyOut892(gpa, &lazy_out);

    var module = try aot_loader_mod.load(cwasm, gpa);
    defer aot_loader_mod.unload(&module, gpa);

    const inst = try aot_runtime_mod.instantiate(&module, gpa);
    defer aot_runtime_mod.destroy(inst);
    try aot_runtime_mod.mapCodeExecutable(inst);

    const driver = try component_aot_compile.setupLazyJit(inst, lazy_out, gpa);
    lazy_out_owned_by_driver = true;
    defer driver.deinit();

    const fn_idx = aot_runtime_mod.findExportFunc(inst, "mixed_phi_loop") orelse return error.ExportNotFound;
    var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;

    // Force mapTrackedExecutableCode to fail with CodeBudgetExceeded after
    // IR passes + applyFunctionPostOptCodegenLowering + codegen succeed.
    aot_runtime_mod.JitCodeCache.budget_bytes = baseline_bytes + 1;
    defer aot_runtime_mod.JitCodeCache.budget_bytes = previous_budget;

    try std.testing.expectError(
        error.CodeBudgetExceeded,
        aot_runtime_mod.callFuncScalar(
            inst,
            fn_idx,
            &.{.i32},
            &.{.i32},
            &.{.{ .i32 = 100 }},
            &results_buf,
        ),
    );
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, inst.lazy_jit.slotState(0));
    try std.testing.expectEqual(baseline_count, aot_runtime_mod.JitCodeCache.mappingCount());
    try std.testing.expectEqual(baseline_bytes, aot_runtime_mod.JitCodeCache.residentBytes());
    try std.testing.expectEqual(
        component_aot_compile.LazyCompileDriver.FuncPrepState.prepared,
        driver.func_prep_states[0],
    );
    try std.testing.expect(irFuncHasParallelCopy1144(&driver.lazy_out.ir_module.functions.items[0]));
    try std.testing.expect(irFuncHasLocalGet1144(&driver.lazy_out.ir_module.functions.items[0]));

    // Raise the budget and retry: must skip re-running IR passes and execute
    // with the exact expected result.
    aot_runtime_mod.JitCodeCache.budget_bytes = previous_budget;
    const retried = try aot_runtime_mod.callFuncScalar(
        inst,
        fn_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 100 }},
        &results_buf,
    );
    try std.testing.expectEqual(referenceMixedPhiLoop1144(100), retried[0].i32);
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.ready, inst.lazy_jit.slotState(0));
}
