//! Compiler-side two-tier JIT driver bridging `AotInstance` / `tiering.zig`
//! to Tier-0 single-pass baseline compilation (`compiler/baseline/x86_64.zig`)
//! and background Tier-1 SSA `.full` recompilation.

const std = @import("std");
const builtin = @import("builtin");
const config = @import("../config.zig");
const platform = @import("../platform/platform.zig");
const threads_feature = @import("../threads_feature.zig");
const core_types = @import("../runtime/common/types.zig");
const core_loader = @import("../runtime/interpreter/loader.zig");
const aot_runtime = @import("../runtime/aot/runtime.zig");
const GlobalSlot = @import("../runtime/common/global_slots.zig").GlobalSlot;
const baseline_x86_64 = @import("../compiler/baseline/x86_64.zig");
const baseline_osr = @import("../compiler/baseline/osr_entry.zig");
const baseline_stack = @import("../compiler/baseline/x86_64_stack.zig");
const control = @import("../compiler/control.zig");
const frontend = @import("../compiler/frontend.zig");
const parallel = @import("../compiler/parallel.zig");
const def_dominance = @import("../compiler/ir/def_dominance.zig");
const ir = @import("../compiler/ir/ir.zig");
const passes = @import("../compiler/ir/passes.zig");
const verifier = @import("../compiler/ir/verifier.zig");
const x86_64_compile = @import("../compiler/codegen/x86_64/compile.zig");
const code_layout = @import("../compiler/codegen/x86_64/code_layout.zig");

pub const JitTier = enum {
    ssa,
    baseline,
    tiered,
};

pub fn jitTierFromEnv(env: *const std.process.Environ.Map) JitTier {
    if (env.get("WAMR_JIT_FULL_OPT")) |v| {
        const on = !(v.len == 0 or std.mem.eql(u8, v, "0") or std.mem.eql(u8, v, "false"));
        if (on) return .ssa;
    }
    if (env.get("WAMR_JIT_TIER")) |v| {
        if (std.mem.eql(u8, v, "ssa")) return .ssa;
        if (std.mem.eql(u8, v, "baseline")) {
            return if (comptime builtin.cpu.arch == .x86_64) .baseline else .ssa;
        }
        if (std.mem.eql(u8, v, "tiered")) {
            return if (comptime builtin.cpu.arch == .x86_64) .tiered else .ssa;
        }
    }
    return if (comptime builtin.cpu.arch == .x86_64) .tiered else .ssa;
}

pub fn tier1ThresholdFromEnv(env: *const std.process.Environ.Map) i32 {
    const raw = env.get("WAMR_JIT_TIER1_THRESHOLD") orelse return 64;
    const parsed = std.fmt.parseInt(i32, raw, 10) catch return 64;
    return if (parsed > 0) parsed else 64;
}

/// Imported directly: `PrecompileOptions` uses it, and must not pull the hosted
/// AOT runtime into freestanding builds.
pub const OsrMode = @import("../runtime/aot/osr.zig").Mode;

/// The variable is read more than once per run; report a bad value only once.
var warned_osr_value: std.atomic.Value(bool) = .init(false);

/// `WAMR_JIT_OSR`: `on` / `1` / `true` and `off` / `0` / `false` turn on-stack
/// replacement on and off (default on). An empty value means off, as for
/// `WAMR_JIT_FULL_OPT`. `force` makes every eligible activation transfer
/// deterministically (testing aid). See docs/design/jit-osr.md.
pub fn osrModeFromEnv(env: *const std.process.Environ.Map) OsrMode {
    const default: OsrMode = .on;
    const raw = env.get("WAMR_JIT_OSR") orelse return default;
    const settings = [_]struct { []const u8, OsrMode }{
        .{ "on", .on },   .{ "1", .on },        .{ "true", .on },
        .{ "off", .off }, .{ "0", .off },       .{ "false", .off },
        .{ "", .off },    .{ "force", .force },
    };
    for (settings) |setting| {
        if (std.ascii.eqlIgnoreCase(raw, setting[0])) return setting[1];
    }
    if (!warned_osr_value.swap(true, .monotonic)) {
        std.log.warn("WAMR_JIT_OSR='{s}' is not one of on|off|1|0|true|false|force; using the default ({t})", .{ raw, default });
    }
    return default;
}

pub fn moduleUsesThreads(module: *const core_types.WasmModule) bool {
    for (module.imports) |imp| {
        if (imp.kind == .function and threads_feature.isThreadSpawnImport(imp.module_name, imp.field_name)) {
            return true;
        }
    }
    return false;
}

/// Returns true if the module imports or exports any table (meaning its
/// functions may be invoked through a shared table with a foreign `VmCtx`).
/// Such modules compile with direct rel32 calls and no hotness probes so
/// they never resolve nested local calls or counters via a foreign `VmCtx`.
pub fn moduleHasSharedTable(module: *const core_types.WasmModule) bool {
    for (module.imports) |imp| {
        if (imp.kind == .table) return true;
    }
    for (module.exports) |exp| {
        if (exp.kind == .table) return true;
    }
    return false;
}

pub fn moduleHasMemory64OrShared(module: *const core_types.WasmModule) bool {
    for (module.imports) |imp| {
        if (imp.kind == .memory) {
            if (imp.memory_type) |mt| {
                if (mt.is_memory64 or mt.is_shared) return true;
            }
        }
    }
    for (module.memories) |mt| {
        if (mt.is_memory64 or mt.is_shared) return true;
    }
    return false;
}

pub fn hostGuardPageBoundsElision(module: *const core_types.WasmModule) bool {
    return !config.unikraft_jit and
        !moduleHasMemory64OrShared(module) and
        @sizeOf(usize) == 8 and
        builtin.os.tag != .windows and
        builtin.os.tag != .wasi and
        builtin.os.tag != .freestanding;
}

pub const BaselineCompileOptions = struct {
    jit_tier: JitTier = .baseline,
    verify_mode: verifier.VerifyMode = if (std.debug.runtime_safety) .after_each_pass else .off,
    guard_page_bounds_elision: bool = false,
    cancel_points: bool = false,
    /// Emit OSR polls at loop headers (`.tiered` only).
    osr: bool = false,
    /// Optional per-local mask of functions to defer lazily behind unique entry
    /// stubs (every deferred function receives its own stub so offsets never alias).
    lazy_skip: []const bool = &.{},
    lazy_entry_stubs: []const bool = &.{},
    /// Threads that may optimize the functions the baseline compiler refuses.
    /// More than one requires a thread-safe allocator. Never changes the output.
    jobs: u32 = 1,
};

pub const BaselineModuleResult = struct {
    code: []u8,
    offsets: []u32,
    fell_back_to_ssa: []bool,
    baseline_compiled: u32,
    ssa_fallback_count: u32,

    pub fn deinit(self: *BaselineModuleResult, allocator: std.mem.Allocator) void {
        allocator.free(self.code);
        allocator.free(self.offsets);
        allocator.free(self.fell_back_to_ssa);
    }
};

const GlobalCallPatch = struct {
    func_idx: u32,
    /// From the start of `func_idx`.
    patch_offset: usize,
    target_func_idx: u32,
};

/// Optimizes the functions the baseline compiler refused; see `parallel.forEach`.
const RefusedWorker = struct {
    pub const Shared = struct {
        module: *const core_types.WasmModule,
        global_offsets: []const GlobalSlot,
        opts: *const BaselineCompileOptions,
        call_lowering: x86_64_compile.LocalCallLowering,
        functions: []const u32,
        results: []?x86_64_compile.FuncCompileResult,
        allocator: std.mem.Allocator,
    };
    shared: *Shared,

    pub fn init(shared: *Shared, _: usize) RefusedWorker {
        return .{ .shared = shared };
    }
    pub fn deinit(_: *RefusedWorker) void {}
    pub fn keepFailure(_: *RefusedWorker) void {}
    pub fn run(self: *RefusedWorker, index: usize) !void {
        const shared = self.shared;
        shared.results[index] = try compileSingleFunctionSsa(
            shared.module,
            shared.functions[index],
            shared.global_offsets,
            shared.opts.verify_mode,
            shared.call_lowering,
            shared.opts.cancel_points,
            shared.opts.guard_page_bounds_elision,
            null,
            shared.allocator,
        );
    }
};

const SsaCompileMetadata = struct {
    func_types: []ir.IrFuncType,
    params: []ir.IrType,
    results: []ir.IrType,
    func_type_indices: []u32,
    global_types: []ir.IrType,

    fn init(module: *const core_types.WasmModule, allocator: std.mem.Allocator) !SsaCompileMetadata {
        var param_count: usize = 0;
        var result_count: usize = 0;
        for (module.types) |func_type| {
            param_count += func_type.params.len;
            result_count += func_type.results.len;
        }

        const func_types = try allocator.alloc(ir.IrFuncType, module.types.len);
        errdefer allocator.free(func_types);
        const params = try allocator.alloc(ir.IrType, param_count);
        errdefer allocator.free(params);
        const results = try allocator.alloc(ir.IrType, result_count);
        errdefer allocator.free(results);

        var param_offset: usize = 0;
        var result_offset: usize = 0;
        for (module.types, func_types) |func_type, *out| {
            const out_params = params[param_offset..][0..func_type.params.len];
            const out_results = results[result_offset..][0..func_type.results.len];
            for (func_type.params, out_params) |ty, *dest| dest.* = frontend.valTypeToIr(ty);
            for (func_type.results, out_results) |ty, *dest| dest.* = frontend.valTypeToIr(ty);
            out.* = .{ .params = out_params, .results = out_results };
            param_offset += out_params.len;
            result_offset += out_results.len;
        }

        const type_indices = try allocator.alloc(u32, module.import_function_count + module.functions.len);
        errdefer allocator.free(type_indices);
        var type_index: usize = 0;
        for (module.imports) |import| {
            if (import.kind != .function) continue;
            type_indices[type_index] = import.func_type_idx orelse return error.InvalidFuncType;
            type_index += 1;
        }
        for (module.functions) |func| {
            type_indices[type_index] = func.type_idx;
            type_index += 1;
        }

        const global_count = module.import_global_count + module.globals.len;
        const global_types = try allocator.alloc(ir.IrType, global_count);
        errdefer allocator.free(global_types);
        var global_index: usize = 0;
        for (module.imports) |import| {
            if (import.kind != .global) continue;
            const global_type = import.global_type orelse return error.InvalidGlobalType;
            global_types[global_index] = frontend.valTypeToIr(global_type.val_type);
            global_index += 1;
        }
        for (module.globals) |global| {
            global_types[global_index] = frontend.valTypeToIr(global.global_type.val_type);
            global_index += 1;
        }

        return .{
            .func_types = func_types,
            .params = params,
            .results = results,
            .func_type_indices = type_indices,
            .global_types = global_types,
        };
    }

    fn deinit(self: *SsaCompileMetadata, allocator: std.mem.Allocator) void {
        allocator.free(self.func_types);
        allocator.free(self.params);
        allocator.free(self.results);
        allocator.free(self.func_type_indices);
        allocator.free(self.global_types);
    }
};

fn compileSingleFunctionSsa(
    module: *const core_types.WasmModule,
    local_idx: u32,
    global_offsets: []const GlobalSlot,
    verify_mode: verifier.VerifyMode,
    local_call_lowering: x86_64_compile.LocalCallLowering,
    cancel_points: bool,
    guard_page: bool,
    ctrl: ?*control.Control,
    allocator: std.mem.Allocator,
) !x86_64_compile.FuncCompileResult {
    return compileFunctionSsa(
        module,
        &module.functions[local_idx],
        local_idx,
        global_offsets,
        verify_mode,
        local_call_lowering,
        cancel_points,
        guard_page,
        ctrl,
        false,
        allocator,
    );
}

/// `func` need not be in `module.functions`: OSR continuations are not. With
/// `has_fallback`, IR that the optimizer left invalid is an error.
fn compileFunctionSsa(
    module: *const core_types.WasmModule,
    func: *const core_types.WasmFunction,
    local_idx: u32,
    global_offsets: []const GlobalSlot,
    verify_mode: verifier.VerifyMode,
    local_call_lowering: x86_64_compile.LocalCallLowering,
    cancel_points: bool,
    guard_page: bool,
    ctrl: ?*control.Control,
    has_fallback: bool,
    allocator: std.mem.Allocator,
) !x86_64_compile.FuncCompileResult {
    if (ctrl) |c| try c.poll();
    const func_type = &module.types[func.type_idx];
    var ir_func = try frontend.lowerFunction(func, func_type, module, allocator);
    defer ir_func.deinit();

    if (ctrl) |c| try c.poll();
    _ = try passes.runFunctionPassesWithOptions(
        &ir_func,
        local_idx,
        module.import_function_count,
        passes.defaultPassesForTarget(.x86_64),
        allocator,
        .{
            .verify_mode = verify_mode,
            .control = ctrl,
        },
    );
    if (ctrl) |c| try c.poll();
    if (has_fallback and !try def_dominance.usesAreDominated(&ir_func, allocator)) return error.UseNotDominated;
    try passes.applyFunctionPostOptCodegenLowering(&ir_func, .x86_64, allocator);
    if (ctrl) |c| try c.poll();

    var metadata = try SsaCompileMetadata.init(module, allocator);
    defer metadata.deinit(allocator);
    if (func.type_idx >= metadata.func_types.len) return error.InvalidFuncType;

    return x86_64_compile.compileFunctionRAWithGlobalOffsetsPublic(
        &ir_func,
        module.import_function_count,
        global_offsets,
        allocator,
        .{
            .local_call_lowering = local_call_lowering,
            .cancel_points = cancel_points,
            .guard_page_bounds_elision = guard_page,
            .func_types = metadata.func_types,
            .func_type_indices = metadata.func_type_indices,
            .global_types = metadata.global_types,
            .declared_results = metadata.func_types[func.type_idx].results,
        },
    );
}

pub fn compileModuleBaseline(
    allocator: std.mem.Allocator,
    module: *const core_types.WasmModule,
    opts: BaselineCompileOptions,
) !BaselineModuleResult {
    const global_offsets = try baseline_x86_64.computeGlobalOffsets(module, allocator);
    defer if (global_offsets.len > 0) allocator.free(global_offsets);

    const func_count = module.functions.len;
    var all_code: std.ArrayList(u8) = .empty;
    errdefer all_code.deinit(allocator);
    const offsets = try allocator.alloc(u32, func_count);
    errdefer allocator.free(offsets);
    const fell_back = try allocator.alloc(bool, func_count);
    errdefer allocator.free(fell_back);
    @memset(fell_back, false);

    var global_patches: std.ArrayList(GlobalCallPatch) = .empty;
    defer global_patches.deinit(allocator);

    const is_tiered = (opts.jit_tier == .tiered) and !moduleHasSharedTable(module);
    const call_lowering: baseline_x86_64.LocalCallLowering = if (is_tiered) .via_funcptrs else .direct_rel32;
    const ssa_call_lowering: x86_64_compile.LocalCallLowering = if (is_tiered) .via_funcptrs else .direct;

    var baseline_count: u32 = 0;
    var refused: std.ArrayList(u32) = .empty;
    defer refused.deinit(allocator);

    for (0..func_count) |fi| {
        offsets[fi] = @intCast(all_code.items.len);

        // Every deferred function always receives its own entry stub so
        // `code_base + offsets[fi]` is unique and never aliases the next function.
        if (fi < opts.lazy_skip.len and opts.lazy_skip[fi]) {
            const func = &module.functions[fi];
            if (func.type_idx >= module.types.len) return error.InvalidFuncType;
            const signature = module.types[func.type_idx];
            var uses_v128 = false;
            for (signature.params) |ty| uses_v128 = uses_v128 or ty == .v128;
            const stub = try x86_64_compile.compileLazyEntryStub(@intCast(fi), uses_v128, allocator);
            defer allocator.free(stub);
            try all_code.appendSlice(allocator, stub);
            continue;
        }

        if (baseline_x86_64.compileFunction(module, @intCast(fi), global_offsets, allocator, .{
            .local_call_lowering = call_lowering,
            .guard_page_bounds_elision = opts.guard_page_bounds_elision,
            .cancel_points = opts.cancel_points,
            .hotness_tracking = is_tiered,
            .osr = is_tiered and opts.osr,
        })) |res| {
            defer allocator.free(res.code);
            defer allocator.free(res.call_patches);
            for (res.call_patches) |p| {
                try global_patches.append(allocator, .{
                    .func_idx = @intCast(fi),
                    .patch_offset = p.patch_offset,
                    .target_func_idx = p.target_func_idx,
                });
            }
            try all_code.appendSlice(allocator, res.code);
            baseline_count += 1;
        } else |err| switch (err) {
            error.BaselineUnsupported => {
                fell_back[fi] = true;
                try refused.append(allocator, @intCast(fi));
            },
            else => return err,
        }
    }

    if (refused.items.len > 0) {
        const results = try allocator.alloc(?x86_64_compile.FuncCompileResult, refused.items.len);
        defer allocator.free(results);
        @memset(results, null);
        defer for (results) |result| if (result) |res| {
            allocator.free(res.code);
            allocator.free(res.call_patches);
        };
        const weights = try allocator.alloc(u32, refused.items.len);
        defer allocator.free(weights);
        // Roughly one instruction for two bytes.
        for (weights, refused.items) |*weight, fi| weight.* = @intCast(module.functions[fi].code.len / 2 + 1);
        var shared: RefusedWorker.Shared = .{
            .module = module,
            .global_offsets = global_offsets,
            .opts = &opts,
            .call_lowering = ssa_call_lowering,
            .functions = refused.items,
            .results = results,
            .allocator = allocator,
        };
        if (try parallel.forEach(RefusedWorker, &shared, weights, opts.jobs, allocator)) |failure| return failure.err;

        // Put each in its place between the baseline functions.
        var merged: std.ArrayList(u8) = .empty;
        errdefer merged.deinit(allocator);
        var copied: usize = 0;
        var next: usize = 0;
        for (offsets, 0..) |*offset, fi| {
            if (next == refused.items.len or refused.items[next] != fi) {
                offset.* = @intCast(merged.items.len + (offset.* - copied));
                continue;
            }
            const res = results[next].?;
            next += 1;
            try merged.appendSlice(allocator, all_code.items[copied..offset.*]);
            copied = offset.*;
            offset.* = @intCast(merged.items.len);
            try merged.appendSlice(allocator, res.code);
            for (res.call_patches) |p| try global_patches.append(allocator, .{
                .func_idx = @intCast(fi),
                .patch_offset = p.patch_offset,
                .target_func_idx = p.target_func_idx,
            });
        }
        try merged.appendSlice(allocator, all_code.items[copied..]);
        all_code.deinit(allocator);
        all_code = merged;
    }

    for (global_patches.items) |p| {
        if (p.target_func_idx < offsets.len) {
            const target_off = offsets[p.target_func_idx];
            const patch_offset = offsets[p.func_idx] + p.patch_offset;
            const rel: i32 = @intCast(@as(i64, @intCast(target_off)) - @as(i64, @intCast(patch_offset + 4)));
            std.mem.writeInt(i32, all_code.items[patch_offset..][0..4], rel, .little);
        }
    }

    return .{
        .code = try all_code.toOwnedSlice(allocator),
        .offsets = offsets,
        .fell_back_to_ssa = fell_back,
        .baseline_compiled = baseline_count,
        .ssa_fallback_count = @intCast(refused.items.len),
    };
}

// ── Per-Instance Background Tiering Driver ──────────────────────────────────

pub const TieringAttachOptions = struct {
    tier1_threshold: i32 = 64,
    lazy_local_indices: []const u32 = &.{},
    skip_tier1_for: []const bool = &.{},
    enable_tier1: bool = true,
    /// Takes effect only in code compiled with `BaselineCompileOptions.osr`.
    osr: OsrMode = .off,
    verify_mode: verifier.VerifyMode = if (std.debug.runtime_safety) .after_each_pass else .off,
    /// The caller keeps `wasm_bytes` until the instance is destroyed; do not copy
    /// them. Most runs are over before the background compiler looks at them.
    borrow_wasm_bytes: bool = false,
    /// Optional non-arena backing allocator for per-job Tier-0/Tier-1 compile
    /// scratch arenas (prevents long-lived component arenas in `wamr serve`
    /// from retaining temporary IR/pass memory across promotions). Defaults to
    /// the `allocator` parameter when null.
    scratch_allocator: ?std.mem.Allocator = null,
};

pub const TieringDriver = struct {
    allocator: std.mem.Allocator,
    scratch_allocator: std.mem.Allocator,
    wasm_bytes: []const u8,
    owns_wasm_bytes: bool,
    verify_mode: verifier.VerifyMode,
    enable_tier1: bool,
    osr: bool,
    /// The instance's eager code polls for cancellation, so every tier must.
    cancel_points: bool,
    shutting_down: *const std.atomic.Value(bool),

    tier0_mutex: platform.Mutex = .init,
    tier0_arena: ?std.heap.ArenaAllocator = null,
    tier0_module: ?core_types.WasmModule = null,
    tier0_global_offsets: []GlobalSlot = &.{},
    tier0_guard_page: bool = false,
    tier0_cancel_points: bool = false,

    worker_arena: ?std.heap.ArenaAllocator = null,
    worker_module: ?core_types.WasmModule = null,
    worker_global_offsets: []GlobalSlot = &.{},
    worker_guard_page: bool = false,
    worker_cancel_points: bool = false,

    inline fn isShuttingDown(self: *const TieringDriver) bool {
        return self.shutting_down.load(.acquire);
    }

    fn isCancelledOpaque(ctx: ?*anyopaque) bool {
        const ptr = ctx orelse return false;
        const self: *const TieringDriver = @ptrCast(@alignCast(ptr));
        return self.isShuttingDown();
    }

    fn ensureTier0ParsedLocked(self: *TieringDriver) aot_runtime.TierCompileError!void {
        if (self.tier0_module != null) return;
        var arena = std.heap.ArenaAllocator.init(self.scratch_allocator);
        errdefer arena.deinit();
        const mod = core_loader.loadValidated(self.wasm_bytes, arena.allocator()) catch return error.CodeMappingFailed;
        const goffs = baseline_x86_64.computeGlobalOffsets(&mod, self.scratch_allocator) catch return error.OutOfMemory;
        self.tier0_arena = arena;
        self.tier0_module = mod;
        self.tier0_global_offsets = goffs;
        self.tier0_guard_page = hostGuardPageBoundsElision(&mod);
        self.tier0_cancel_points = self.cancel_points or moduleUsesThreads(&mod);
    }

    fn ensureWorkerParsed(self: *TieringDriver) aot_runtime.TierCompileError!void {
        if (self.isShuttingDown()) return error.CodeMappingFailed;
        if (self.worker_module != null) return;
        var arena = std.heap.ArenaAllocator.init(self.scratch_allocator);
        errdefer arena.deinit();
        const mod = core_loader.loadValidated(self.wasm_bytes, arena.allocator()) catch return error.CodeMappingFailed;
        if (self.isShuttingDown()) return error.CodeMappingFailed;
        const goffs = baseline_x86_64.computeGlobalOffsets(&mod, self.scratch_allocator) catch return error.OutOfMemory;
        self.worker_arena = arena;
        self.worker_module = mod;
        self.worker_global_offsets = goffs;
        self.worker_guard_page = hostGuardPageBoundsElision(&mod);
        self.worker_cancel_points = self.cancel_points or moduleUsesThreads(&mod);
    }

    fn compileTier0Fn(ctx_opaque: *anyopaque, local_idx: u32) aot_runtime.TierCompileError!aot_runtime.LazyCompiledFunc {
        const self: *TieringDriver = @ptrCast(@alignCast(ctx_opaque));
        self.tier0_mutex.lock();
        defer self.tier0_mutex.unlock();

        try self.ensureTier0ParsedLocked();
        const mod = &self.tier0_module.?;
        if (local_idx >= mod.functions.len) return error.CodeMappingFailed;

        // Per-job arena freed immediately after mapping executable code.
        var job_arena = std.heap.ArenaAllocator.init(self.scratch_allocator);
        defer job_arena.deinit();
        const ja = job_arena.allocator();

        const code_bytes: []u8 = blk: {
            if (baseline_x86_64.compileFunction(mod, local_idx, self.tier0_global_offsets, ja, .{
                .local_call_lowering = .via_funcptrs,
                .guard_page_bounds_elision = self.tier0_guard_page,
                .cancel_points = self.tier0_cancel_points,
                .hotness_tracking = self.enable_tier1,
                .osr = self.osr,
            })) |res| {
                break :blk res.code;
            } else |err| switch (err) {
                error.BaselineUnsupported => {
                    const ssa_res = compileSingleFunctionSsa(
                        mod,
                        local_idx,
                        self.tier0_global_offsets,
                        self.verify_mode,
                        .via_funcptrs,
                        self.tier0_cancel_points,
                        self.tier0_guard_page,
                        null,
                        ja,
                    ) catch |se| return if (se == error.OutOfMemory) error.OutOfMemory else error.CodeMappingFailed;
                    break :blk ssa_res.code;
                },
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.CodeMappingFailed,
            }
        };

        return aot_runtime.mapTrackedExecutableCode(code_bytes) catch |err| switch (err) {
            error.CodeBudgetExceeded => error.CodeBudgetExceeded,
            error.OutOfMemory => error.OutOfMemory,
            else => error.CodeMappingFailed,
        };
    }

    fn compileTier1Fn(ctx_opaque: *anyopaque, local_idx: u32) aot_runtime.TierCompileError!aot_runtime.LazyCompiledFunc {
        const self: *TieringDriver = @ptrCast(@alignCast(ctx_opaque));
        return self.compileOptimized(local_idx, null);
    }

    fn compileOsrFn(ctx_opaque: *anyopaque, local_idx: u32, loop_offset: u32) aot_runtime.TierCompileError!aot_runtime.LazyCompiledFunc {
        const self: *TieringDriver = @ptrCast(@alignCast(ctx_opaque));
        return self.compileOptimized(local_idx, loop_offset);
    }

    /// Compile the whole function, or with `osr_loop` its continuation from
    /// that loop header. Runs on the worker thread only.
    fn compileOptimized(self: *TieringDriver, local_idx: u32, osr_loop: ?u32) aot_runtime.TierCompileError!aot_runtime.LazyCompiledFunc {
        if (self.isShuttingDown()) return error.CodeMappingFailed;

        try self.ensureWorkerParsed();
        const mod = &self.worker_module.?;
        if (local_idx >= mod.functions.len) return error.CodeMappingFailed;

        // Per-job scratch arena backed by non-arena allocator; all IR/pass/regalloc
        // temporaries are reclaimed immediately when this function finishes.
        var job_arena = std.heap.ArenaAllocator.init(self.scratch_allocator);
        defer job_arena.deinit();
        const ja = job_arena.allocator();

        var ctrl = control.Control{
            .context = self,
            .cancelled = &TieringDriver.isCancelledOpaque,
            .remaining_polls = std.math.maxInt(u64),
            .max_blocks_per_function = std.math.maxInt(usize),
            .max_instructions_per_function = std.math.maxInt(usize),
            .max_functions = std.math.maxInt(usize),
            .max_function_bytes = std.math.maxInt(usize),
            .max_locals = std.math.maxInt(usize),
            .max_code_bytes = std.math.maxInt(usize),
        };

        const osr_plan: ?baseline_osr.Plan = if (osr_loop) |loop_offset|
            baseline_osr.plan(mod, local_idx, loop_offset, self.worker_global_offsets, ja, .{
                .local_call_lowering = .via_funcptrs,
                .guard_page_bounds_elision = self.worker_guard_page,
                .cancel_points = self.worker_cancel_points,
                .hotness_tracking = true,
                .osr = true,
            }) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.CodeMappingFailed
        else
            null;

        const ssa_res = compileFunctionSsa(
            if (osr_plan) |*p| &p.module else mod,
            if (osr_plan) |*p| &p.func else &mod.functions[local_idx],
            local_idx,
            self.worker_global_offsets,
            self.verify_mode,
            .via_funcptrs,
            self.worker_cancel_points,
            self.worker_guard_page,
            &ctrl,
            true,
            ja,
        ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.CodeMappingFailed;
        const code = if (osr_plan) |*p| try p.link(ssa_res.code, ja) else ssa_res.code;
        const stack_bytes = if (osr_plan) |*p| p.stackBytes(ssa_res.frame_bytes) else 0;
        // Windows grows the stack one guard page at a time, and optimized
        // prologues do not probe. Do not let a transfer step over that page.
        if (builtin.os.tag == .windows and stack_bytes >= baseline_stack.max_baseline_frame_bytes) return error.CodeMappingFailed;

        if (self.isShuttingDown()) return error.CodeMappingFailed;

        var mapped = aot_runtime.mapTrackedExecutableCode(code) catch |err| return switch (err) {
            error.CodeBudgetExceeded => error.CodeBudgetExceeded,
            error.OutOfMemory => error.OutOfMemory,
            else => error.CodeMappingFailed,
        };
        mapped.stack_bytes = stack_bytes;
        return mapped;
    }

    fn destroyCtxFn(ctx_opaque: *anyopaque) void {
        const self: *TieringDriver = @ptrCast(@alignCast(ctx_opaque));
        if (self.tier0_global_offsets.len > 0) self.scratch_allocator.free(self.tier0_global_offsets);
        if (self.tier0_arena) |*a| a.deinit();
        if (self.worker_global_offsets.len > 0) self.scratch_allocator.free(self.worker_global_offsets);
        if (self.worker_arena) |*a| a.deinit();
        if (self.owns_wasm_bytes) self.allocator.free(self.wasm_bytes);
        self.allocator.destroy(self);
    }
};

comptime {
    std.debug.assert(baseline_osr.body_alignment == code_layout.block_size);
    // The baseline compiler cannot import the runtime; pin the shared layout.
    if (!config.unikraft_jit) {
        std.debug.assert(@offsetOf(aot_runtime.VmCtx, "osr_countdown") == baseline_stack.vmctx_osr_countdown_field);
        std.debug.assert(@offsetOf(aot_runtime.VmCtx, "osr_poll_fn") == baseline_stack.vmctx_osr_poll_fn_field);
        std.debug.assert(@offsetOf(aot_runtime.OsrActivation, "countdown") == 0);
        std.debug.assert(@offsetOf(aot_runtime.OsrActivation, "polls") == 4);
    }
}

pub const AttachError = error{ OutOfMemory, UnsupportedOptions };

pub fn attachTiering(
    inst: *aot_runtime.AotInstance,
    wasm_bytes: []const u8,
    opts: TieringAttachOptions,
    allocator: std.mem.Allocator,
) AttachError!void {
    if (comptime config.unikraft_jit or builtin.cpu.arch != .x86_64) {
        if (opts.lazy_local_indices.len > 0) return error.UnsupportedOptions;
        return;
    }
    const func_count = inst.module.func_count;
    if (func_count == 0) return;
    const has_shared_table = inst.module.imported_tables.len > 0 or blk: {
        for (inst.module.exports) |e| if (e.kind == .table) break :blk true;
        break :blk false;
    };
    if (has_shared_table) {
        if (opts.lazy_local_indices.len > 0) return error.UnsupportedOptions;
        return;
    }
    const allow_tier1 = opts.enable_tier1 and core_types.table_mutex_enabled;
    const osr_mode: OsrMode = if (allow_tier1) opts.osr else .off;

    const scratch_alloc = opts.scratch_allocator orelse allocator;

    const bytes = if (opts.borrow_wasm_bytes) wasm_bytes else try allocator.dupe(u8, wasm_bytes);
    errdefer if (!opts.borrow_wasm_bytes) allocator.free(bytes);

    const driver = try allocator.create(TieringDriver);
    errdefer allocator.destroy(driver);
    driver.* = .{
        .allocator = allocator,
        .scratch_allocator = scratch_alloc,
        .wasm_bytes = bytes,
        .owns_wasm_bytes = !opts.borrow_wasm_bytes,
        .verify_mode = opts.verify_mode,
        .enable_tier1 = allow_tier1,
        .osr = osr_mode != .off,
        .cancel_points = inst.module.hasCancelPoints(),
        .shutting_down = &inst.tiering.shutting_down,
    };

    const slots = try allocator.alloc(aot_runtime.TierSlot, func_count);
    errdefer allocator.free(slots);
    const counters = try allocator.alloc(i32, func_count);
    errdefer allocator.free(counters);

    const import_count = inst.module.import_function_count;
    for (0..func_count) |fi| {
        const func_idx = import_count + fi;
        const eager_addr: usize = if (func_idx < inst.funcptrs.len) inst.funcptrs[func_idx] else 0;
        const skip_t1 = fi < opts.skip_tier1_for.len and opts.skip_tier1_for[fi];
        slots[fi] = .{
            .state = if (skip_t1 or !allow_tier1) .tier1_ready else .tier0_ready,
            .active_addr = .init(eager_addr),
            .initial_addr = .init(eager_addr),
        };
        counters[fi] = if (skip_t1 or !allow_tier1) std.math.maxInt(i32) else opts.tier1_threshold;
    }

    for (opts.lazy_local_indices) |lidx| {
        if (lidx < func_count) {
            slots[lidx].state = .pending;
            slots[lidx].active_addr.store(0, .monotonic);
            counters[lidx] = if (allow_tier1) opts.tier1_threshold else std.math.maxInt(i32);
        }
    }

    inst.tiering = .{
        .slots = slots,
        .hot_counters = counters,
        .tier1_threshold = opts.tier1_threshold,
        .allocator = allocator,
        .compile_ctx = driver,
        .compile_tier0_fn = &TieringDriver.compileTier0Fn,
        .compile_tier1_fn = if (allow_tier1) &TieringDriver.compileTier1Fn else null,
        .destroy_ctx_fn = &TieringDriver.destroyCtxFn,
        .publish_ctx = inst,
        .publish_fn = &aot_runtime.publishTieredAddr,
        .osr = .{ .mode = osr_mode, .compile_fn = &TieringDriver.compileOsrFn },
    };
}
