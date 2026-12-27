//! #625 phase 2 — precompile → manifest → loadManifest → instantiate
//! round-trip smoke test.
//!
//! Builds a minimal component binary (preamble + one core module +
//! one core instance) in-process, runs `precompileComponent` against
//! a tmp directory, reads it back with `loadManifest`, and hands the
//! resulting `PrecompiledCore` slice to `instantiateWithOptions`.
//! Confirms the AOT artifact loaded from disk drives the same code
//! path the phase 1 smoke test exercises with in-memory bytes.

const std = @import("std");
const zamr = @import("zamr");
const SegmentOffset = zamr.initializers.SegmentOffset;
const aot_harness = @import("aot_harness.zig");

const config = zamr.config;
const instance = zamr.component_instance;
const core_types = zamr.types;
const aot_runtime_mod = zamr.aot_runtime;
const aot_loader_mod = zamr.aot_loader;
const component_aot = zamr.component_aot;
const component_aot_compile = zamr.component_aot_compile;

/// Same i32->i32 +42 module used by the phase-1 smoke test.
const core_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x03, 0x02, 0x01, 0x00, 0x05, 0x03, 0x01, 0x00,
    0x01, 0x07, 0x12, 0x02, 0x06, 'm',  'e',  'm',
    'o',  'r',  'y',  0x02, 0x00, 0x05, 'a',  'd',
    'd',  '4',  '2',  0x00, 0x00, 0x0a, 0x09, 0x01,
    0x07, 0x00, 0x20, 0x00, 0x41, 0x2a, 0x6a, 0x0b,
};

/// LEB128-encode a u32 into `out` (assumed large enough; 5 bytes max).
fn writeLeb(out: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u32) !void {
    var x = v;
    while (true) {
        var b: u8 = @intCast(x & 0x7f);
        x >>= 7;
        if (x != 0) b |= 0x80;
        try out.append(allocator, b);
        if (x == 0) break;
    }
}

fn buildMinimalComponent(allocator: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    // Preamble: magic + component version (0x0001_000d little-endian).
    try out.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00 });

    // Section 1 (core_module): raw wasm bytes, prefixed by LEB size.
    try out.append(allocator, 1);
    try writeLeb(&out, allocator, @intCast(core_wasm.len));
    try out.appendSlice(allocator, &core_wasm);

    // Section 2 (core_instance): instantiate the same module twice.
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(allocator);
    try writeLeb(&body, allocator, 2); // count
    for (0..2) |_| {
        try body.append(allocator, 0x00); // tag
        try writeLeb(&body, allocator, 0); // module_idx
        try writeLeb(&body, allocator, 0); // arg_count
    }

    try out.append(allocator, 2);
    try writeLeb(&out, allocator, @intCast(body.items.len));
    try out.appendSlice(allocator, body.items);

    return out.toOwnedSlice(allocator);
}

fn buildTwoCoreComponent(allocator: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00 });
    for (0..2) |_| {
        try out.append(allocator, 1);
        try writeLeb(&out, allocator, @intCast(core_wasm.len));
        try out.appendSlice(allocator, &core_wasm);
    }
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(allocator);
    try writeLeb(&body, allocator, 2);
    for (0..2) |module_index| {
        try body.append(allocator, 0x00);
        try writeLeb(&body, allocator, @intCast(module_index));
        try writeLeb(&body, allocator, 0);
    }
    try out.append(allocator, 2);
    try writeLeb(&out, allocator, @intCast(body.items.len));
    try out.appendSlice(allocator, body.items);
    return out.toOwnedSlice(allocator);
}

test "#625 phase 2: precompile + loadManifest + instantiate round-trip" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const component_bytes = try buildMinimalComponent(allocator);
    defer allocator.free(component_bytes);

    // tmp dir that we own + clean up. Path is `.zig-cache/tmp/<sub_path>`
    // per `std.testing.tmpDir`'s implementation. The manifest sidecar
    // lives at `<tmp>/component.cwasm.json` with cores at
    // `<tmp>/component.<N>.cwasm`.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const manifest_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/component.cwasm.json", .{tmp.sub_path});
    defer allocator.free(manifest_path);

    // Precompile + write manifest.
    var precomp = try component_aot_compile.precompileComponent(allocator, component_bytes, manifest_path, .{});
    defer precomp.deinit();
    try std.testing.expectEqual(@as(usize, 1), precomp.manifest.modules.len);

    // Load manifest from disk, verifying hashes + build id.
    var loaded = try component_aot.loadManifest(allocator, manifest_path, component_bytes);
    defer loaded.deinit();

    const pcs = loaded.precompiledCores();
    try std.testing.expectEqual(@as(usize, 1), pcs.len);
    try std.testing.expectEqual(@as(u32, 0), pcs[0].module_idx);
    const shared_code = pcs[0].loaded_module.?.code.?;
    try std.testing.expectEqual(@as(usize, 1), shared_code.referenceCount());
    // v4 manifests stamp `core_wasm` for slice-identity matching
    // across the runtime's separate parse of `component_bytes`.
    try std.testing.expect(pcs[0].core_wasm != null);

    // Parse `component_bytes` (rather than building a `Component`
    // literal here) so the `core_modules[i].data` slices the
    // runtime sees come from the same backing buffer the loader's
    // re-parse saw — matching slice identities are what
    // `findPrecompiled` uses to resolve a `PrecompiledCore`
    // produced from disk. (#676)
    var parse_arena = std.heap.ArenaAllocator.init(allocator);
    defer parse_arena.deinit();
    const component = try zamr.component_loader.load(component_bytes, parse_arena.allocator());
    const component_sha256 = component_aot.sha256Hex(component_bytes);
    try std.testing.expectEqualStrings(&component_sha256, precomp.manifest.component_sha256);
    const core_sha256 = component_aot.sha256Hex(component.core_modules[0].data);
    try std.testing.expectEqualStrings(&core_sha256, precomp.manifest.modules[0].core_sha256);
    const cwasm_bytes = try tmp.dir.readFileAlloc(
        std.testing.io,
        precomp.manifest.modules[0].path,
        allocator,
        .unlimited,
    );
    defer allocator.free(cwasm_bytes);
    const cwasm_sha256 = component_aot.sha256Hex(cwasm_bytes);
    try std.testing.expectEqualStrings(&cwasm_sha256, precomp.manifest.modules[0].sha256);

    const inst = try instance.instantiateWithOptions(&component, allocator, .{
        .precompiled_cores = pcs,
    });
    defer inst.deinit();

    try std.testing.expectEqual(@as(usize, 2), inst.core_instances.len);
    try std.testing.expect(inst.core_instances[0].module_inst == null);
    const ai = inst.core_instances[0].aot_inst orelse return error.TestFailed;
    const sibling = inst.core_instances[1].aot_inst orelse return error.TestFailed;
    try std.testing.expectEqual(@as(usize, 2), shared_code.referenceCount());
    try std.testing.expect(ai.module == sibling.module);
    try std.testing.expect(ai.code_base != sibling.code_base);

    const inst2 = try instance.instantiateWithOptions(&component, allocator, .{
        .precompiled_cores = pcs,
    });
    defer inst2.deinit();
    const ai2 = inst2.core_instances[0].aot_inst orelse return error.TestFailed;
    try std.testing.expectEqual(@as(usize, 3), shared_code.referenceCount());
    try std.testing.expect(ai.module == ai2.module);
    try std.testing.expectEqual(ai.code_base, ai2.code_base);

    const be = inst.core_instances[0].backend() orelse return error.TestFailed;
    const fn_idx = be.findExportFunc("add42") orelse return error.TestFailed;

    const param_types = [_]core_types.ValType{.i32};
    const result_types = [_]core_types.ValType{.i32};
    const args = [_]core_types.Value{.{ .i32 = 100 }};
    var results_buf: [1]aot_runtime_mod.ScalarResult = .{.{ .i32 = 0 }};
    const results = try aot_runtime_mod.callFuncScalar(
        ai,
        fn_idx,
        &param_types,
        &result_types,
        &args,
        &results_buf,
    );
    try std.testing.expectEqual(@as(usize, 1), results.len);
    try std.testing.expectEqual(@as(i32, 142), results[0].i32);

    const manifest_module = precomp.manifest.modules[0];
    const bad_manifest = try std.fmt.allocPrint(
        allocator,
        "{{\"version\":{d},\"zamr_build_id\":\"{s}\",\"component_digest\":\"{s}\",\"component_sha256\":\"{s}\",\"modules\":[{{\"idx\":{d},\"path\":\"{s}\",\"digest\":\"00\",\"sha256\":\"{s}\",\"core_sha256\":\"{s}\"}}]}}",
        .{
            precomp.manifest.version,
            precomp.manifest.zamr_build_id,
            precomp.manifest.component_digest,
            precomp.manifest.component_sha256,
            manifest_module.idx,
            manifest_module.path,
            manifest_module.sha256,
            manifest_module.core_sha256,
        },
    );
    defer allocator.free(bad_manifest);
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "component.cwasm.json",
        .data = bad_manifest,
    });
    try std.testing.expectError(
        error.CwasmHashInvalid,
        component_aot.loadManifest(allocator, manifest_path, component_bytes),
    );
}

test "manifest falls back when a later core is noncanonical" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const component_bytes = try buildTwoCoreComponent(allocator);
    defer allocator.free(component_bytes);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const manifest_path = try std.fmt.allocPrint(
        allocator,
        ".zig-cache/tmp/{s}/component.cwasm.json",
        .{tmp.sub_path},
    );
    defer allocator.free(manifest_path);
    var precomp = try component_aot_compile.precompileComponent(
        allocator,
        component_bytes,
        manifest_path,
        .{},
    );
    defer precomp.deinit();
    try std.testing.expectEqual(@as(usize, 2), precomp.manifest.modules.len);

    const second = precomp.manifest.modules[1];
    const canonical = try tmp.dir.readFileAlloc(
        std.testing.io,
        second.path,
        allocator,
        .unlimited,
    );
    defer allocator.free(canonical);
    const text_len: usize = std.mem.readInt(u32, canonical[60..64], .little);
    const text_end = 64 + text_len;
    var noncanonical: std.ArrayList(u8) = .empty;
    defer noncanonical.deinit(allocator);
    try noncanonical.appendSlice(allocator, canonical[0..56]);
    try noncanonical.appendSlice(allocator, canonical[text_end..]);
    try noncanonical.appendSlice(allocator, canonical[56..text_end]);
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = second.path,
        .data = noncanonical.items,
    });

    const entries = try allocator.dupe(
        component_aot.ManifestModuleEntry,
        precomp.manifest.modules,
    );
    defer allocator.free(entries);
    const second_digest = try component_aot.manifestDigestHex(
        allocator,
        noncanonical.items,
    );
    const second_sha256 = component_aot.sha256Hex(noncanonical.items);
    entries[1].digest = &second_digest;
    entries[1].sha256 = &second_sha256;
    const manifest: component_aot.Manifest = .{
        .version = precomp.manifest.version,
        .zamr_build_id = precomp.manifest.zamr_build_id,
        .component_digest = precomp.manifest.component_digest,
        .component_sha256 = precomp.manifest.component_sha256,
        .modules = entries,
    };
    var json: std.Io.Writer.Allocating = .init(allocator);
    defer json.deinit();
    var stringify: std.json.Stringify = .{
        .writer = &json.writer,
        .options = .{ .whitespace = .indent_2 },
    };
    try stringify.write(manifest);
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "component.cwasm.json",
        .data = json.written(),
    });

    var loaded = try component_aot.loadManifest(
        allocator,
        manifest_path,
        component_bytes,
    );
    defer loaded.deinit();
    try std.testing.expectEqual(@as(usize, 2), loaded.precompiledCores().len);
    try std.testing.expect(loaded.loaded_modules[0] != null);
    try std.testing.expect(loaded.loaded_modules[1] == null);
}

fn call(ai: *aot_runtime_mod.AotInstance, name: []const u8, args: []const i32, comptime returns: bool) !i32 {
    const function = aot_runtime_mod.findExportFunc(ai, name) orelse return error.TestFailed;
    const params: [2]core_types.ValType = .{ .i32, .i32 };
    var values: [2]core_types.Value = undefined;
    for (args, values[0..args.len]) |arg, *value| value.* = .{ .i32 = arg };
    var buffer: [1]aot_runtime_mod.ScalarResult = .{.{ .i32 = 0 }};
    const types: []const core_types.ValType = if (returns) &.{.i32} else &.{};
    const results = try aot_runtime_mod.callFuncScalar(ai, function, params[0..args.len], types, values[0..args.len], &buffer);
    return if (returns) results[0].i32 else 0;
}

test "two instances of one core in a component keep their functions apart" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const component_bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/regressions/shared-code/two-instances.wasm", allocator, .limited(1 << 20));
    defer allocator.free(component_bytes);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const manifest_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/component.cwasm.json", .{tmp.sub_path});
    defer allocator.free(manifest_path);
    var precomp = try component_aot_compile.precompileComponent(allocator, component_bytes, manifest_path, .{});
    defer precomp.deinit();
    var loaded = try component_aot.loadManifest(allocator, manifest_path, component_bytes);
    defer loaded.deinit();
    var parse_arena = std.heap.ArenaAllocator.init(allocator);
    defer parse_arena.deinit();
    const component = try zamr.component_loader.load(component_bytes, parse_arena.allocator());
    const inst = try instance.instantiateWithOptions(&component, allocator, .{ .precompiled_cores = loaded.precompiledCores() });
    defer inst.deinit();

    var pair: [2]*aot_runtime_mod.AotInstance = undefined;
    var found: usize = 0;
    for (inst.core_instances) |entry| {
        const ai = entry.aot_inst orelse continue;
        if (aot_runtime_mod.findExportFunc(ai, "copy") == null) continue;
        pair[found] = ai;
        found += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), found);
    for (pair, [_]i32{ 5, 7 }, [_]i32{ 116, 229 }) |ai, stored, expected| {
        _ = try call(ai, "init", &.{stored}, false);
        try std.testing.expectEqual(expected, try call(ai, "own", &.{}, true));
    }
    // Each stores its function; the other one copies the entry.
    const table = pair[0].tables[0];
    for (pair, [_]*aot_runtime_mod.AotInstance{ pair[1], pair[0] }, [_]i32{ 0, 2 }) |owner, copier, slot| {
        _ = try call(owner, "put", &.{slot}, false);
        _ = try call(copier, "copy", &.{ slot, slot + 1 }, false);
        for (table.elements[@intCast(slot)..][0..2]) |element|
            try std.testing.expectEqual(@as(?*anyopaque, @ptrCast(owner)), element.aot_inst);
    }
}

test "an instance whose segments failed keeps its functions apart from a later instance of its core" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const component_bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/regressions/shared-code/failed-instance.wasm", allocator, .limited(1 << 20));
    defer allocator.free(component_bytes);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const manifest_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/component.cwasm.json", .{tmp.sub_path});
    defer allocator.free(manifest_path);
    var precomp = try component_aot_compile.precompileComponent(allocator, component_bytes, manifest_path, .{});
    defer precomp.deinit();
    var loaded = try component_aot.loadManifest(allocator, manifest_path, component_bytes);
    defer loaded.deinit();
    var parse_arena = std.heap.ArenaAllocator.init(allocator);
    defer parse_arena.deinit();
    const component = try zamr.component_loader.load(component_bytes, parse_arena.allocator());
    // Without `aot_only`, a core whose active segments fail is kept, and instantiation goes on.
    const inst = try instance.instantiateWithOptions(&component, allocator, .{
        .precompiled_cores = loaded.precompiledCores(),
        .aot_only = false,
    });
    defer inst.deinit();

    try std.testing.expectEqual(@as(usize, 1), inst.failed_core_instances.items.len);
    const first = inst.failed_core_instances.items[0].aot_inst orelse return error.TestFailed;
    var found: ?*aot_runtime_mod.AotInstance = null;
    for (inst.core_instances) |entry| {
        const ai = entry.aot_inst orelse continue;
        if (aot_runtime_mod.findExportFunc(ai, "copy") != null) found = ai;
    }
    const second = found orelse return error.TestFailed;
    try std.testing.expect(second.code_base != first.code_base);

    const table = second.tables[0];
    try std.testing.expectEqual(@as(?*anyopaque, @ptrCast(first)), table.elements[0].aot_inst);
    try std.testing.expectEqual(@as(?*anyopaque, @ptrCast(second)), table.elements[1].aot_inst);
    _ = try call(second, "copy", &.{ 0, 3 }, false);
    try std.testing.expectEqual(@as(?*anyopaque, @ptrCast(first)), table.elements[3].aot_inst);
}

test "#979 component AOT core compile preserves mixed data segment indices" {
    const allocator = std.testing.allocator;
    const wasm = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "tests/wasi-threads/mixed-active-passive.wasm",
        allocator,
        .unlimited,
    );
    defer allocator.free(wasm);

    for ([_]zamr.passes.TargetArch{ .x86_64, .aarch64 }) |target_arch| {
        const cwasm = try component_aot_compile.compileCoreWasm(
            allocator,
            wasm,
            .{ .target_arch = target_arch },
        );
        defer allocator.free(cwasm);
        const module = try aot_loader_mod.load(cwasm, allocator);
        defer aot_loader_mod.unload(&module, allocator);

        try std.testing.expectEqual(@as(usize, 2), module.data_segments.len);
        try std.testing.expectEqual(SegmentOffset{ .constant = 0 }, module.data_segments[0].offset);
        try std.testing.expectEqual(SegmentOffset.passive, module.data_segments[1].offset);
    }
}

test "#889: precompileComponentInMemory lazy-JIT attaches for a single-core component" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    // `add42` is a leaf function (no calls), so it only needs the
    // arch-neutral #862 lazy-JIT path; unlike the #887/#888 non-leaf
    // and trampoline mechanisms, this doesn't require x86_64-only
    // gating (see #890's aarch64 leaf-function parity).

    const allocator = std.testing.allocator;
    const component_bytes = try buildMinimalComponent(allocator);
    defer allocator.free(component_bytes);

    var in_mem = try component_aot_compile.precompileComponentInMemory(allocator, component_bytes, .{
        .lazy_jit = true,
    });
    defer in_mem.deinit();

    var parse_arena = std.heap.ArenaAllocator.init(allocator);
    defer parse_arena.deinit();
    const component = try zamr.component_loader.load(component_bytes, parse_arena.allocator());

    const inst = try instance.instantiateWithOptions(&component, allocator, in_mem.instantiationOptions());
    defer inst.deinit();

    const ai = inst.core_instances[0].aot_inst orelse return error.TestFailed;
    try std.testing.expectEqual(@as(usize, 1), ai.lazy_jit.slot_states.len);
    try std.testing.expectEqual(@as(usize, 1), ai.lazy_jit.compiled.len);
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.pending, ai.lazy_jit.slotState(0));
    try std.testing.expect(ai.lazy_jit.compiled[0] == null);

    const fn_idx = aot_runtime_mod.findExportFunc(ai, "add42") orelse return error.TestFailed;
    var results_buf: [1]aot_runtime_mod.ScalarResult = .{.{ .i32 = 0 }};

    const first = try aot_runtime_mod.callFuncScalar(
        ai,
        fn_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 100 }},
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 142), first[0].i32);
    try std.testing.expectEqual(aot_runtime_mod.LazyJitState.SlotState.ready, ai.lazy_jit.slotState(0));
    const compiled_addr = ai.lazy_jit.compiled[0].?.addr;

    const second = try aot_runtime_mod.callFuncScalar(
        ai,
        fn_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 0 }},
        &results_buf,
    );
    try std.testing.expectEqual(@as(i32, 42), second[0].i32);
    try std.testing.expectEqual(@intFromPtr(compiled_addr), @intFromPtr(ai.lazy_jit.compiled[0].?.addr));
}

test "tables and references reach deferred functions, also of a second instance" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const bytes = @embedFile("lazy_jit_tables");
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const component = try zamr.component_loader.load(bytes, arena.allocator());

    // A new instance for each export, so that its call is the first one.
    for (component.exports) |exported| {
        errdefer std.debug.print("export {s}\n", .{exported.name});
        var in_mem = try component_aot_compile.precompileComponentInMemory(allocator, bytes, .{ .pass_preset = .fast, .lazy_jit = true });
        defer in_mem.deinit();
        var options = in_mem.instantiationOptions();
        options.aot_only = true;
        const inst = try instance.instantiateWithOptions(&component, allocator, options);
        defer inst.deinit();
        try inst.linkImports(.empty);
        for (0..2) |_| {
            var results: [1]zamr.canonical_abi.InterfaceValue = undefined;
            try zamr.component_executor.callComponentFunc(inst, exported.name, &.{}, &results, allocator);
            try std.testing.expectEqual(7, results[0].u32);
        }
    }
}

test "regression: a failing setupLazyJit still consumes the sidecar exactly once (no double free/leak)" {
    if (comptime !config.lazy_jit) return error.SkipZigTest;
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    // Reproduces the ownership bug fixed alongside 4e5b14c8:
    // `InMemoryPrecompiled.attachLazyJit` used to null its
    // `lazy_sidecars[idx]` slot only *after* a successful
    // `setupLazyJit` call. But `setupLazyJit` always takes ownership
    // of the `LazyJitOut` it's given — on success the returned driver
    // owns it, and on failure it has already torn it down itself
    // (via `driver.deinit()`'s `errdefer`, once the driver exists, or
    // directly, before that). So a failed `setupLazyJit` left the
    // stale, already-freed `LazyJitOut` reachable from
    // `self.lazy_sidecars[idx]`, and `InMemoryPrecompiled.deinit()`
    // would later free/deinit it a second time.
    //
    // Drives `setupLazyJit`'s real allocator parameter through a
    // `std.testing.FailingAllocator` so every one of its allocations
    // — `func_prep_states` and `LazyCompileDriver` itself inside
    // `LazyCompileDriver.init`, then `slot_states`, `compiled`, and
    // `trampolines` (`add42` is a leaf function needing no trampoline,
    // so no trampoline-pool allocations follow) — fails in turn,
    // covering both the pre-driver-creation and post-driver-creation
    // ownership-handoff windows. The backing allocator is
    // `std.testing.allocator` itself, whose safety checks abort the
    // process on a double free, so this test would crash (not merely
    // fail an assertion) if the ownership bug were reintroduced.
    const gpa = std.testing.allocator;
    const component_bytes = try buildMinimalComponent(gpa);
    defer gpa.free(component_bytes);

    var fail_index: usize = 0;
    while (fail_index <= 5) : (fail_index += 1) {
        var in_mem = try component_aot_compile.precompileComponentInMemory(gpa, component_bytes, .{
            .lazy_jit = true,
        });
        defer in_mem.deinit();
        try std.testing.expect(in_mem.lazy_sidecars[0] != null);

        const pcs = in_mem.precompiledCores();
        const module = try gpa.create(aot_loader_mod.AotModule);
        defer gpa.destroy(module);
        module.* = try aot_loader_mod.load(pcs[0].cwasm_bytes, gpa);
        defer aot_loader_mod.unload(module, gpa);

        const inst = try aot_runtime_mod.instantiate(module, gpa);
        defer aot_runtime_mod.destroy(inst);
        try aot_runtime_mod.mapCodeExecutable(inst);

        const opts = in_mem.instantiationOptions();
        const hook = opts.lazy_jit_attach orelse return error.TestFailed;

        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_index });
        const result = hook.attach_fn(hook.ctx, &pcs[0], inst, failing.allocator());

        // Whatever the outcome, the sidecar slot must be consumed:
        // exactly one owner (either the failed `setupLazyJit` call
        // itself, or the returned driver) now handles `lazy_out`'s
        // lifetime, never `InMemoryPrecompiled.deinit()`.
        try std.testing.expect(in_mem.lazy_sidecars[0] == null);

        if (fail_index < 5) {
            try std.testing.expectError(error.OutOfMemory, result);
        } else {
            const handle = (try result) orelse return error.TestFailed;
            handle.deinit();
        }
    }
}

test "#625 phase 2: loadManifest rejects mismatched component bytes" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const component_bytes = try buildMinimalComponent(allocator);
    defer allocator.free(component_bytes);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const manifest_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/component.cwasm.json", .{tmp.sub_path});
    defer allocator.free(manifest_path);

    var precomp = try component_aot_compile.precompileComponent(allocator, component_bytes, manifest_path, .{});
    defer precomp.deinit();

    // The component mismatch has diagnostic priority even when a referenced
    // core is unreadable.
    const parent = std.fs.path.dirname(manifest_path) orelse ".";
    const core_path = try std.fmt.allocPrint(
        allocator,
        "{s}/{s}",
        .{ parent, precomp.manifest.modules[0].path },
    );
    defer allocator.free(core_path);
    try std.Io.Dir.cwd().deleteFile(std.testing.io, core_path);
    const other_bytes = [_]u8{ 0xde, 0xad, 0xbe, 0xef };
    try std.testing.expectError(error.ManifestComponentMismatch, component_aot.loadManifest(allocator, manifest_path, &other_bytes));

    const component_path = try std.fmt.allocPrint(
        allocator,
        ".zig-cache/tmp/{s}/other.wasm",
        .{tmp.sub_path},
    );
    defer allocator.free(component_path);
    try std.Io.Dir.cwd().writeFile(std.testing.io, .{
        .sub_path = component_path,
        .data = &other_bytes,
    });
    const file = try std.Io.Dir.cwd().openFile(std.testing.io, component_path, .{});
    defer file.close(std.testing.io);
    const stat = try file.stat(std.testing.io);
    const destination = try allocator.alloc(u8, other_bytes.len);
    defer allocator.free(destination);
    try std.testing.expectError(
        error.ManifestComponentMismatch,
        component_aot.loadManifestFromOpenComponent(
            allocator,
            manifest_path,
            destination,
            .{ .io = std.testing.io, .file = file, .initial_stat = stat },
        ),
    );
}
