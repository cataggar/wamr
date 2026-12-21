//! #860 — fast/baseline compile preset for the in-process JIT path.
//!
//! Two things are verified here:
//!
//!  1. Correctness: the `.fast` preset (`passes.jit_fast_passes` /
//!     `x86_64_jit_fast_passes`) still produces a correctly-executing
//!     AOT module — skipping the heavier global-analysis passes must
//!     never change observable behavior, only compile latency /
//!     steady-state codegen quality.
//!  2. The measured effect: compiling a real, non-trivial module
//!     (CoreMark) with `.fast` is faster than the `.full` default and
//!     the resulting `.cwasm` still loads successfully. This is a
//!     coarse regression guard (`fast` must not regress to `>= full`
//!     time) rather than a strict perf gate — see the PR description
//!     for the actual measured numbers on this repo's benchmark
//!     hardware, gathered via `WAMR_AOT_PASS_TIMING=1 wamrc compile`
//!     (aggregated per-pass elapsed time) plus direct `.full` vs
//!     `.fast` timing of `compileCoreWasm` itself.

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");

const aot_loader_mod = wamr.aot_loader;
const aot_runtime_mod = wamr.aot_runtime;
const component_aot_compile = wamr.component_aot_compile;

const can_exec_aot = switch (@import("builtin").cpu.arch) {
    .x86_64, .aarch64 => true,
    else => false,
};

/// Portable monotonic-clock read in nanoseconds, mirroring
/// `passes.passTimingNowNs` (this repo's `std` version has no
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
        .windows => blk: {
            const ntdll = std.os.windows.ntdll;
            var counter: std.os.windows.LARGE_INTEGER = undefined;
            var freq: std.os.windows.LARGE_INTEGER = undefined;
            _ = ntdll.RtlQueryPerformanceCounter(&counter);
            _ = ntdll.RtlQueryPerformanceFrequency(&freq);
            const ticks: u128 = @intCast(counter);
            const hz: u128 = @intCast(freq);
            break :blk @as(u64, @truncate(ticks * std.time.ns_per_s / hz));
        },
        else => 0,
    };
}

// Same "add42" fixture used by `jit_thread_safety_test.zig`: one
// exported function `add42(x: i32) -> i32` computing `x + 42`.
const add42_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x03, 0x02, 0x01, 0x00, 0x05, 0x03, 0x01, 0x00,
    0x01, 0x07, 0x12, 0x02, 0x06, 'm',  'e',  'm',
    'o',  'r',  'y',  0x02, 0x00, 0x05, 'a',  'd',
    'd',  '4',  '2',  0x00, 0x00, 0x0a, 0x09, 0x01,
    0x07, 0x00, 0x20, 0x00, 0x41, 0x2a, 0x6a, 0x0b,
};

// CoreMark's WASI core module: 73 functions, loops, and branches —
// unlike `add42_wasm` this actually exercises the passes the `.fast`
// preset skips (loop-invariant hoisting, GVN, dominator-based
// redundant-load forwarding), so it's the fixture used for the
// compile-time comparison below.
const coremark_wasm = @embedFile("coremark_wasm");

test "#860: .fast preset produces a correctly-executing module" {
    if (comptime !can_exec_aot) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    const cwasm = try component_aot_compile.compileCoreWasm(gpa, &add42_wasm, .{
        .pass_preset = .fast,
    });
    defer gpa.free(cwasm);

    var module = try aot_loader_mod.load(cwasm, gpa);
    defer aot_loader_mod.unload(&module, gpa);

    const inst = try aot_runtime_mod.instantiate(&module, gpa);
    defer aot_runtime_mod.destroy(inst);
    try aot_runtime_mod.mapCodeExecutable(inst);

    const func_idx = aot_runtime_mod.findExportFunc(inst, "add42") orelse return error.ExportNotFound;
    var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;
    const results = try aot_runtime_mod.callFuncScalar(
        inst,
        func_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 100 }},
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 142), results[0].i32);
}

test "#860: .fast preset compiles CoreMark faster than .full and still loads" {
    if (comptime !can_exec_aot) return error.SkipZigTest;

    const gpa = std.testing.allocator;

    const full_start = nowNs();
    const full_cwasm = try component_aot_compile.compileCoreWasm(gpa, coremark_wasm, .{
        .pass_preset = .full,
    });
    defer gpa.free(full_cwasm);
    const full_ns = nowNs() - full_start;

    const fast_start = nowNs();
    const fast_cwasm = try component_aot_compile.compileCoreWasm(gpa, coremark_wasm, .{
        .pass_preset = .fast,
    });
    defer gpa.free(fast_cwasm);
    const fast_ns = nowNs() - fast_start;

    std.debug.print(
        "[#860] CoreMark compileCoreWasm: full={d}us ({d} bytes) fast={d}us ({d} bytes)\n",
        .{ full_ns / 1000, full_cwasm.len, fast_ns / 1000, fast_cwasm.len },
    );

    // Both presets must produce a module that still loads (correctness);
    // the JIT default (`.fast`) must not be slower than `.full` — this
    // is a loose regression guard, not a strict perf gate, since CI
    // hardware timing has noise, but `.fast` doing strictly less work
    // than `.full` should never lose on any host.
    var full_module = try aot_loader_mod.load(full_cwasm, gpa);
    defer aot_loader_mod.unload(&full_module, gpa);
    var fast_module = try aot_loader_mod.load(fast_cwasm, gpa);
    defer aot_loader_mod.unload(&fast_module, gpa);

    try std.testing.expect(fast_ns <= full_ns);
}

// Non-trivial leaf loop + diamond-phi fixture:
//   (module
//     (func $sum_loop (export "sum_loop") (param $n i32) (result i32)
//       (local $i i32) (local $acc i32)
//       (block $done
//         (loop $next
//           (br_if $done (i32.ge_s (local.get $i) (local.get $n)))
//           (if (i32.and (local.get $i) (i32.const 1))
//             (then (local.set $acc (i32.add (local.get $acc) (i32.mul (local.get $i) (i32.const 3)))))
//             (else (local.set $acc (i32.xor (local.get $acc) (i32.add (local.get $i) (i32.const 7))))))
//           (local.set $i (i32.add (local.get $i) (i32.const 1)))
//           (br $next)))
//       (local.get $acc)))
const phi_loop_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    // Type section: (i32) -> (i32)
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    // Function section: 1 function of type 0
    0x03, 0x02, 0x01, 0x00,
    // Export section: "sum_loop" -> func 0
    0x07, 0x0c, 0x01, 0x08,
    's',  'u',  'm',  '_',  'l',  'o',  'o',  'p',
    0x00, 0x00,
    // Code section: 1 function body (57 bytes)
    0x0a, 0x3b, 0x01, 0x39, 0x01, 0x02,
    0x7f, 0x02, 0x40, 0x03, 0x40, 0x20, 0x01, 0x20,
    0x00, 0x4e, 0x0d, 0x01, 0x20, 0x01, 0x41, 0x01,
    0x71, 0x04, 0x40, 0x20, 0x02, 0x20, 0x01, 0x41,
    0x03, 0x6c, 0x6a, 0x21, 0x02, 0x05, 0x20, 0x02,
    0x20, 0x01, 0x41, 0x07, 0x6a, 0x73, 0x21, 0x02,
    0x0b, 0x20, 0x01, 0x41, 0x01, 0x6a, 0x21, 0x01,
    0x0c, 0x00, 0x0b, 0x0b, 0x20, 0x02, 0x0b,
};

fn referenceSumLoop(n: i32) i32 {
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

fn irFuncHasParallelCopy(func: *const wamr.ir.IrFunction) bool {
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.op == .parallel_copy) return true;
        }
    }
    return false;
}

fn irModuleHasParallelCopy(ir_module: *const wamr.ir.IrModule) bool {
    for (ir_module.functions.items) |*func| {
        if (irFuncHasParallelCopy(func)) return true;
    }
    return false;
}

const WamrcPipelineResult = struct {
    code: []u8,
    offsets: []u32,
    has_parallel_copy: bool,

    fn deinit(self: *WamrcPipelineResult, allocator: std.mem.Allocator) void {
        allocator.free(self.code);
        allocator.free(self.offsets);
    }
};

fn compileLikeWamrc(
    allocator: std.mem.Allocator,
    wasm_bytes: []const u8,
    target_arch: wamr.passes.TargetArch,
    apply_post_opt_lowering: bool,
) !WamrcPipelineResult {
    var module_arena = std.heap.ArenaAllocator.init(allocator);
    defer module_arena.deinit();
    const module = try wamr.loader.load(wasm_bytes, module_arena.allocator());

    var ir_module = try wamr.frontend.lowerModule(&module, allocator);
    defer ir_module.deinit();

    _ = try wamr.passes.runPassesWithOptions(
        &ir_module,
        wamr.passes.defaultPassesForTarget(target_arch),
        allocator,
        .{
            .verify_mode = if (std.debug.runtime_safety) .after_each_pass else .off,
        },
    );
    if (apply_post_opt_lowering) {
        try wamr.passes.applyPostOptCodegenLowering(&ir_module, target_arch, allocator);
    }
    const has_parallel_copy = irModuleHasParallelCopy(&ir_module);

    const guard_page_bounds_elision =
        !ir_module.has_memory64 and
        !ir_module.has_shared_memory and
        @sizeOf(usize) == 8 and
        builtin.os.tag != .windows and
        builtin.os.tag != .wasi and
        builtin.os.tag != .freestanding;

    const compiled = switch (target_arch) {
        .x86_64 => try wamr.x86_64_compile.compileModuleCachedWithOptions(&ir_module, null, allocator, .{
            .guard_page_bounds_elision = guard_page_bounds_elision,
        }),
        .aarch64 => try wamr.aarch64_compile.compileModuleCachedWithOptions(&ir_module, null, allocator, .{
            .guard_page_bounds_elision = guard_page_bounds_elision,
        }),
    };
    defer {
        for (compiled.cache_functions) |*f| {
            allocator.free(f.code);
            allocator.free(f.call_patches);
        }
        allocator.free(compiled.cache_functions);
    }

    return .{
        .code = compiled.code,
        .offsets = compiled.offsets,
        .has_parallel_copy = has_parallel_copy,
    };
}

test "#1144: compileCoreWasm(.full) emits byte-identical native code to wamrc compile on x86_64 and aarch64" {
    const gpa = std.testing.allocator;

    for ([_]wamr.passes.TargetArch{ .x86_64, .aarch64 }) |target_arch| {
        var wamrc_lowered = try compileLikeWamrc(gpa, &phi_loop_wasm, target_arch, true);
        defer wamrc_lowered.deinit(gpa);
        var wamrc_unlowered = try compileLikeWamrc(gpa, &phi_loop_wasm, target_arch, false);
        defer wamrc_unlowered.deinit(gpa);

        // Ensure the fixture actually exercises coalescePhiLocalsToParallelCopy
        // and that skipping applyPostOptCodegenLowering changes emitted bytes.
        try std.testing.expect(wamrc_lowered.has_parallel_copy);
        try std.testing.expect(!wamrc_unlowered.has_parallel_copy);
        try std.testing.expect(!std.mem.eql(u8, wamrc_lowered.code, wamrc_unlowered.code));

        const cwasm = try component_aot_compile.compileCoreWasm(gpa, &phi_loop_wasm, .{
            .target_arch = target_arch,
            .pass_preset = .full,
        });
        defer gpa.free(cwasm);

        var loaded = try aot_loader_mod.load(cwasm, gpa);
        defer aot_loader_mod.unload(&loaded, gpa);

        try std.testing.expect(loaded.text_section != null);
        try std.testing.expectEqualSlices(u8, wamrc_lowered.code, loaded.text_section.?);
        try std.testing.expectEqualSlices(u32, wamrc_lowered.offsets, loaded.func_offsets);

        const is_host = (target_arch == .x86_64 and builtin.cpu.arch == .x86_64) or
            (target_arch == .aarch64 and builtin.cpu.arch == .aarch64);
        if (can_exec_aot and is_host) {
            const inst = try aot_runtime_mod.instantiate(&loaded, gpa);
            defer aot_runtime_mod.destroy(inst);
            try aot_runtime_mod.mapCodeExecutable(inst);

            const func_idx = aot_runtime_mod.findExportFunc(inst, "sum_loop") orelse return error.ExportNotFound;
            var results_buf: [1]aot_runtime_mod.ScalarResult = undefined;
            const results = try aot_runtime_mod.callFuncScalar(
                inst,
                func_idx,
                &.{.i32},
                &.{.i32},
                &.{.{ .i32 = 100 }},
                &results_buf,
            );
            try std.testing.expectEqual(referenceSumLoop(100), results[0].i32);
        }
    }
}

test "#1144: lazy-JIT deferred functions receive applyPostOptCodegenLowering on x86_64 and aarch64" {
    const gpa = std.testing.allocator;

    for ([_]wamr.passes.TargetArch{ .x86_64, .aarch64 }) |target_arch| {
        const eager_cwasm = try component_aot_compile.compileCoreWasm(gpa, &phi_loop_wasm, .{
            .target_arch = target_arch,
            .pass_preset = .full,
        });
        defer gpa.free(eager_cwasm);
        var eager_mod = try aot_loader_mod.load(eager_cwasm, gpa);
        defer aot_loader_mod.unload(&eager_mod, gpa);

        var lazy_out: component_aot_compile.LazyJitOut = .{};
        const lazy_cwasm = try component_aot_compile.compileCoreWasmCached(
            gpa,
            &phi_loop_wasm,
            .{
                .target_arch = target_arch,
                .pass_preset = .full,
                .lazy_jit = true,
                .lazy_defer_passes = true,
            },
            .{ .lazy_jit_out = &lazy_out },
        );
        defer gpa.free(lazy_cwasm);

        const driver = try component_aot_compile.LazyCompileDriver.init(lazy_out, gpa);
        defer driver.deinit();

        try std.testing.expectEqual(@as(usize, 1), driver.lazy_out.lazy_local_indices.len);
        try std.testing.expectEqual(@as(u32, 0), driver.lazy_out.lazy_local_indices[0]);
        try std.testing.expect(!driver.lazy_out.eager_passes_ran_for_lazy);

        // Before lazy materialization, the deferred function must not have had
        // post-opt codegen lowering run eagerly.
        try std.testing.expect(!irFuncHasParallelCopy(&driver.lazy_out.ir_module.functions.items[0]));

        // Materialize via LazyCompileDriver: must run both deferred passes and
        // applyFunctionPostOptCodegenLowering, matching eager codegen byte-for-byte.
        const lazy_code = try driver.compileFunctionBytes(0);
        defer gpa.free(lazy_code);

        try std.testing.expect(irFuncHasParallelCopy(&driver.lazy_out.ir_module.functions.items[0]));
        try std.testing.expectEqualSlices(u8, eager_mod.text_section.?, lazy_code);
    }
}
