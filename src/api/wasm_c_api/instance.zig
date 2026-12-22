//! Module instantiation and export lookup for `wasm.h`:
//! `wasm_instance_new`, `wasm_instance_exports`, and WASI-integrated
//! instantiation backing `wamr_instance_new_wasi` / `wamr_store_set_wasi`.

const std = @import("std");
const config = @import("../../config.zig");
const core_types = @import("../../runtime/common/types.zig");
const ExecEnv = @import("../../runtime/common/exec_env.zig").ExecEnv;
const interp_instance = @import("../../runtime/interpreter/instance.zig");
const interp = @import("../../runtime/interpreter/interp.zig");
const aot_runtime = @import("../../runtime/aot/runtime.zig");
const wasi_mod = @import("../../wasi/wasi.zig");
const c = @import("c_types.zig");
const refs = @import("refs.zig");
const ty = @import("types.zig");
const engine = @import("engine.zig");
const module_mod = @import("module.zig");
const externs = @import("externs.zig");
const func_mod = @import("func.zig");
const wasi_api = @import("wasi.zig");

const alloc = c.allocator;

fn retainImport(
    retained: *std.ArrayListUnmanaged(*c.WasmExtern),
    ext: *c.WasmExtern,
) !void {
    const dup_ext: *c.WasmExtern = @ptrCast(refs.refCopy(ext) orelse return error.OutOfMemory);
    retained.append(alloc(), dup_ext) catch |err| {
        refs.refDelete(dup_ext);
        return err;
    };
}

// ---------------------------------------------------------------------------
// InstanceObj
// ---------------------------------------------------------------------------

pub const InstanceObj = struct {
    header: c.RefHeader,
    store: *engine.StoreObj,
    module: *module_mod.ModuleObj,
    backend: c.WamrBackend,

    interp_inst: if (config.interp) ?*core_types.ModuleInstance else void =
        if (config.interp) null else {},
    aot_inst: if (config.aot) ?*aot_runtime.AotInstance else void =
        if (config.aot) null else {},

    wasi_state: ?*wasi_mod.WasiProcessState = null,
    wasi_instance: ?*wasi_api.WasiInstanceObj = null,
    /// Retains imported `wasm_extern_t*` handles (host callbacks, memories,
    /// globals, tables) for the lifetime of this instance. Store-owned
    /// retention ensures zero reference cycles and store-scoped lifetimes.
    retained_imports: std.ArrayListUnmanaged(*c.WasmExtern) = .empty,
    registered_in_store: bool = false,

    fn destroyHdr(hdr: *c.RefHeader) void {
        const self: *InstanceObj = @fieldParentPtr("header", hdr);
        if (comptime config.interp) {
            if (self.interp_inst) |ii| interp_instance.destroy(ii);
        }
        if (comptime config.aot) {
            if (self.aot_inst) |ai| aot_runtime.destroy(ai);
        }
        if (self.wasi_state) |ws| ws.deinit();
        if (self.wasi_instance) |wi| wi.release();
        for (self.retained_imports.items) |ext| refs.refDelete(ext);
        self.retained_imports.deinit(alloc());
        self.module.header.release();
        alloc().destroy(self);
    }

    pub fn fromC(ptr: ?*c.WasmInstance) ?*InstanceObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromCConst(ptr: ?*const c.WasmInstance) ?*const InstanceObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn asC(self: *InstanceObj) *c.WasmInstance {
        return @ptrCast(self);
    }

    pub fn createExportedFunc(self: *InstanceObj, func_idx: u32) ?*func_mod.FuncObj {
        if (comptime config.interp) {
            if (self.interp_inst) |ii| {
                const ft = ii.module.getFuncType(func_idx) orelse return null;
                const ft_obj = ty.ExternTypeObj.createFuncFromSlices(ft.params, ft.results) orelse return null;
                return func_mod.FuncObj.createInterpExport(self.store, ft_obj, self, func_idx) orelse {
                    ft_obj.destroy();
                    return null;
                };
            }
        }
        if (comptime config.aot) {
            if (self.aot_inst) |ai| {
                const ft = module_mod.aotGetFuncType(ai.module, func_idx) orelse return null;
                const ft_obj = ty.ExternTypeObj.createFuncFromSlices(ft.params, ft.results) orelse return null;
                return func_mod.FuncObj.createAotExport(self.store, ft_obj, self, func_idx) orelse {
                    ft_obj.destroy();
                    return null;
                };
            }
        }
        return null;
    }
};

// ---------------------------------------------------------------------------
// Instantiation error & trap helpers
// ---------------------------------------------------------------------------

const InstError = error{
    Failed,
    OutOfMemory,
};

fn failWithTrap(trap_out: ?*?*c.WasmTrap, msg: []const u8) InstError {
    if (trap_out) |out| {
        if (out.* == null) {
            out.* = if (refs.TrapObj.create(msg)) |t| t.asC() else null;
        }
    }
    return error.Failed;
}

fn limitsCompatible(actual_min: u64, actual_max: ?u64, req_min: u64, req_max: ?u64) bool {
    if (actual_min < req_min) return false;
    if (req_max) |rm| {
        const am = actual_max orelse return false;
        if (am > rm) return false;
    }
    return true;
}

fn valTypeKindMatches(actual: core_types.ValType, expected: core_types.ValType) bool {
    const ak = c.WasmValKind.fromCore(actual) orelse return actual == expected;
    const ek = c.WasmValKind.fromCore(expected) orelse return actual == expected;
    return ak == ek;
}

fn interpWasiSlotAdapter(env_opaque: *anyopaque, ctx_opaque: ?*anyopaque) core_types.HostFnError!void {
    const host_fn: core_types.HostFn = @ptrCast(@alignCast(ctx_opaque orelse return error.Trap));
    return host_fn(env_opaque);
}

fn clampMemorySandbox(mem: *core_types.MemoryInstance, max_pages_cap: u32) void {
    if (max_pages_cap == 0) return;
    mem.max_pages = @min(mem.max_pages, max_pages_cap);
    mem.memory_type.limits.max = @min(
        mem.memory_type.limits.max orelse @as(u64, max_pages_cap),
        @as(u64, max_pages_cap),
    );
    if (mem.shared_control) |ctrl| {
        ctrl.max_pages = @min(ctrl.max_pages, max_pages_cap);
    }
}

fn clampTableSandbox(tbl: *core_types.TableInstance, max_elems_cap: u32) void {
    if (max_elems_cap == 0) return;
    tbl.table_type.limits.max = @min(
        tbl.table_type.limits.max orelse @as(u64, max_elems_cap),
        @as(u64, max_elems_cap),
    );
}

fn globalHasNonNullFuncRef(g: *const externs.GlobalObj) bool {
    if (g.ref_value != null) return true;
    return switch (g.core_global.value) {
        .funcref => |v| v != null,
        .nonfuncref => |v| v != null,
        else => false,
    };
}

// ---------------------------------------------------------------------------
// Instantiation core (Interpreter & AOT/JIT)
// ---------------------------------------------------------------------------

pub fn instantiateModule(
    store: *engine.StoreObj,
    mod: *module_mod.ModuleObj,
    explicit_wasi_cfg: ?*const wasi_api.WasiConfigObj,
    imports_opt: ?*const c.WasmExternVec,
    trap_out: ?*?*c.WasmTrap,
) ?*InstanceObj {
    if (trap_out) |t| t.* = null;

    // Re-check store engine policy (backend & fuel) even if `mod` was created
    // in another store or obtained via `wasm_module_share`/`wasm_module_obtain`.
    if (!module_mod.isBackendAllowedForStore(store, mod.backend)) {
        _ = failWithTrap(trap_out, "module backend is incompatible with store engine policy") catch {};
        return null;
    }

    if (comptime config.interp) {
        if (mod.interp_module != null) {
            return instantiateInterpImpl(store, mod, explicit_wasi_cfg, imports_opt, trap_out) catch |err| {
                if (err == error.OutOfMemory and trap_out != null and trap_out.?.* == null) {
                    trap_out.?.* = if (refs.TrapObj.create("out of memory")) |t| t.asC() else null;
                }
                return null;
            };
        }
    }
    if (comptime config.aot) {
        if (mod.aot_module != null) {
            return instantiateAotImpl(store, mod, explicit_wasi_cfg, imports_opt, trap_out) catch |err| {
                if (err == error.OutOfMemory and trap_out != null and trap_out.?.* == null) {
                    trap_out.?.* = if (refs.TrapObj.create("out of memory")) |t| t.asC() else null;
                }
                return null;
            };
        }
    }
    _ = failWithTrap(trap_out, "module has no active backend") catch {};
    return null;
}

fn instantiateInterpImpl(
    store: *engine.StoreObj,
    mod: *module_mod.ModuleObj,
    explicit_wasi_cfg: ?*const wasi_api.WasiConfigObj,
    imports_opt: ?*const c.WasmExternVec,
    trap_out: ?*?*c.WasmTrap,
) InstError!*InstanceObj {
    if (comptime !config.interp) return failWithTrap(trap_out, "interpreter backend not enabled");
    store.instantiation_mutex.lock();
    var instantiation_locked = true;
    defer if (instantiation_locked) store.instantiation_mutex.unlock();
    const wasm_mod = &(mod.interp_module.?);

    const max_mem_cap = store.engine.cfg.max_memory_pages;
    if (max_mem_cap > 0) {
        for (wasm_mod.memories) |mt| {
            if (mt.limits.min > max_mem_cap) {
                return failWithTrap(trap_out, "memory size exceeds configured max_memory_pages");
            }
        }
    }
    const max_tbl_cap = store.engine.cfg.max_table_elements;
    if (max_tbl_cap > 0) {
        for (wasm_mod.tables) |tt| {
            if (tt.limits.min > max_tbl_cap) {
                return failWithTrap(trap_out, "table size exceeds configured max_table_elements");
            }
        }
    }

    const supplied_slice: []const ?*c.WasmExtern = if (imports_opt) |iv| iv.slice() else &.{};
    const auto_wasi_cfg = explicit_wasi_cfg orelse store.wasi_config;

    var mem_imports: std.ArrayListUnmanaged(*core_types.MemoryInstance) = .empty;
    defer mem_imports.deinit(alloc());
    var table_imports: std.ArrayListUnmanaged(*core_types.TableInstance) = .empty;
    defer table_imports.deinit(alloc());
    var global_imports: std.ArrayListUnmanaged(*core_types.GlobalInstance) = .empty;
    defer global_imports.deinit(alloc());

    var retained: std.ArrayListUnmanaged(*c.WasmExtern) = .empty;
    errdefer {
        for (retained.items) |ext| refs.refDelete(ext);
        retained.deinit(alloc());
    }

    const n_func_imports = wasm_mod.import_function_count;
    const host_entries: []?core_types.HostFnEntry = if (n_func_imports > 0)
        try alloc().alloc(?core_types.HostFnEntry, n_func_imports)
    else
        &.{};
    var host_entries_transferred = false;
    errdefer if (!host_entries_transferred and host_entries.len > 0) alloc().free(host_entries);
    if (host_entries.len > 0) @memset(host_entries, null);

    const cross_mask: []bool = if (n_func_imports > 0)
        try alloc().alloc(bool, n_func_imports)
    else
        &.{};
    defer if (cross_mask.len > 0) alloc().free(cross_mask);
    if (cross_mask.len > 0) @memset(cross_mask, false);

    var bound_wasi_inst: ?*wasi_api.WasiInstanceObj = null;
    var needs_auto_wasi = explicit_wasi_cfg != null;
    var func_slot: u32 = 0;

    for (wasm_mod.imports, 0..) |imp, i| {
        const supplied: ?*c.WasmExtern = if (i < supplied_slice.len) supplied_slice[i] else null;
        switch (imp.kind) {
            .function => {
                const tidx = imp.func_type_idx orelse return failWithTrap(trap_out, "invalid function import type");
                if (tidx >= wasm_mod.types.len) return failWithTrap(trap_out, "invalid function import type index");
                const expected_ft = wasm_mod.types[tidx];

                if (supplied) |ext| {
                    const fn_obj = func_mod.FuncObj.fromExtern(ext) orelse
                        return failWithTrap(trap_out, "incompatible import type: expected function");
                    if (fn_obj.store != store) return failWithTrap(trap_out, "function import belongs to a different store");
                    if (!fn_obj.func_type.funcMatches(expected_ft.params, expected_ft.results)) {
                        return failWithTrap(trap_out, "incompatible function import signature");
                    }
                    try retainImport(&retained, ext);

                    cross_mask[func_slot] = true;
                    switch (fn_obj.variant) {
                        .wasi => |w| {
                            if (bound_wasi_inst == null) bound_wasi_inst = w.wasi_instance;
                            const wasi_fn = wasi_api.resolveInterpWasiFn(w.field_name) orelse
                                return failWithTrap(trap_out, "unsupported WASI import function");
                            host_entries[func_slot] = .{
                                .func = &interpWasiSlotAdapter,
                                .ctx = @ptrCast(@constCast(wasi_fn)),
                            };
                        },
                        else => {
                            host_entries[func_slot] = .{
                                .func = &func_mod.interpHostCallbackAdapter,
                                .ctx = fn_obj,
                            };
                        },
                    }
                } else if (auto_wasi_cfg != null and wasi_api.isWasiModuleName(imp.module_name)) {
                    const wasi_fn = wasi_api.resolveInterpWasiFn(imp.field_name) orelse
                        return failWithTrap(trap_out, "unresolved WASI import function");
                    cross_mask[func_slot] = true;
                    host_entries[func_slot] = .{
                        .func = &interpWasiSlotAdapter,
                        .ctx = @ptrCast(@constCast(wasi_fn)),
                    };
                    needs_auto_wasi = true;
                } else {
                    return failWithTrap(trap_out, "missing function import");
                }
                func_slot += 1;
            },
            .memory => {
                const ext = supplied orelse return failWithTrap(trap_out, "missing memory import");
                const mem_obj = externs.MemoryObj.fromExtern(ext) orelse
                    return failWithTrap(trap_out, "incompatible import type: expected memory");
                if (mem_obj.store != store) return failWithTrap(trap_out, "memory import belongs to a different store");
                const req = imp.memory_type orelse return failWithTrap(trap_out, "invalid memory import type");
                if (max_mem_cap > 0 and mem_obj.core_memory.pageCount() > max_mem_cap) {
                    return failWithTrap(trap_out, "imported memory exceeds max_memory_pages");
                }
                if (!limitsCompatible(
                    mem_obj.core_memory.pageCount(),
                    mem_obj.core_memory.memory_type.limits.max,
                    req.limits.min,
                    req.limits.max,
                )) {
                    return failWithTrap(trap_out, "incompatible memory import limits");
                }
                try retainImport(&retained, ext);
                try mem_imports.append(alloc(), mem_obj.core_memory);
            },
            .table => {
                const ext = supplied orelse return failWithTrap(trap_out, "missing table import");
                const tbl_obj = externs.TableObj.fromExtern(ext) orelse
                    return failWithTrap(trap_out, "incompatible import type: expected table");
                if (tbl_obj.store != store) return failWithTrap(trap_out, "table import belongs to a different store");
                const req = imp.table_type orelse return failWithTrap(trap_out, "invalid table import type");
                if (max_tbl_cap > 0 and tbl_obj.core_table.elements.len > max_tbl_cap) {
                    return failWithTrap(trap_out, "imported table exceeds max_table_elements");
                }
                if (!valTypeKindMatches(tbl_obj.core_table.table_type.elem_type, req.elem_type) or
                    !limitsCompatible(
                        tbl_obj.core_table.elements.len,
                        tbl_obj.core_table.table_type.limits.max,
                        req.limits.min,
                        req.limits.max,
                    ))
                {
                    return failWithTrap(trap_out, "incompatible table import type or limits");
                }
                if (store.findAotTableOwner(tbl_obj.core_table) != null) {
                    return failWithTrap(trap_out, "sharing a table between interpreter and AOT/JIT instances is unsupported");
                }
                if (req.elem_tidx != 0xFFFF_FFFF) {
                    // Host-created `wasm_table_new` lacks concrete `elem_tidx`
                    // metadata so post-import `wasm_table_set` could smuggle a
                    // wrong-signature function into `call_ref`. Fail closed!
                    const src_owner = tbl_obj.owner_instance orelse
                        return failWithTrap(trap_out, "cannot import untyped host table into typed funcref import");
                    const src_tidx = tbl_obj.core_table.table_type.elem_tidx;
                    if (src_tidx == 0xFFFF_FFFF or src_owner.interp_inst == null) {
                        return failWithTrap(trap_out, "cannot import untyped table into typed funcref import");
                    }
                    if (req.elem_tidx >= wasm_mod.types.len) {
                        return failWithTrap(trap_out, "invalid typed funcref table import");
                    }
                    const expected_ft = wasm_mod.types[req.elem_tidx];
                    const src_mod = src_owner.interp_inst.?.module;
                    if (src_tidx >= src_mod.types.len or !std.mem.eql(core_types.ValType, src_mod.types[src_tidx].params, expected_ft.params) or !std.mem.eql(core_types.ValType, src_mod.types[src_tidx].results, expected_ft.results)) {
                        return failWithTrap(trap_out, "typed funcref table signature mismatch");
                    }
                    for (tbl_obj.core_table.elements) |elem| {
                        const handle = elem.c_api_funcref orelse continue;
                        const r = store.lookupCApiFuncrefCopy(handle) orelse
                            return failWithTrap(trap_out, "incompatible typed funcref table element");
                        defer refs.refDelete(r);
                        const f = func_mod.FuncObj.fromRef(r) orelse
                            return failWithTrap(trap_out, "incompatible typed funcref table element");
                        if (!f.func_type.funcMatches(expected_ft.params, expected_ft.results)) {
                            return failWithTrap(trap_out, "typed funcref table signature mismatch");
                        }
                    }
                }
                try retainImport(&retained, ext);
                try table_imports.append(alloc(), tbl_obj.core_table);
            },
            .global => {
                const ext = supplied orelse return failWithTrap(trap_out, "missing global import");
                const glb_obj = externs.GlobalObj.fromExtern(ext) orelse
                    return failWithTrap(trap_out, "incompatible import type: expected global");
                if (glb_obj.store != store) return failWithTrap(trap_out, "global import belongs to a different store");
                const req = imp.global_type orelse return failWithTrap(trap_out, "invalid global import type");
                if (glb_obj.core_global.global_type.mutability != req.mutability or
                    !valTypeKindMatches(glb_obj.core_global.global_type.val_type, req.val_type))
                {
                    return failWithTrap(trap_out, "incompatible global import type");
                }
                if (req.mutability == .mutable and req.val_type.isFuncRef()) {
                    // GlobalInstance stores a numeric function index plus one
                    // side-band source_module pointer. Guest global.set cannot
                    // update per-value provenance, so sharing is not sound.
                    return failWithTrap(trap_out, "mutable funcref global imports are unsupported by interpreter");
                }
                if (req.val_type.isFuncRef() and req.type_idx != 0xFFFF_FFFF) {
                    // Reject untyped host-created globals imported into a
                    // concrete `(ref null $t)` / `(ref $t)` global import.
                    const src_owner = glb_obj.owner_instance orelse
                        return failWithTrap(trap_out, "cannot import untyped host global into typed funcref import");
                    const src_tidx = glb_obj.core_global.global_type.type_idx;
                    if (src_tidx == 0xFFFF_FFFF or src_owner.interp_inst == null) {
                        return failWithTrap(trap_out, "cannot import untyped global into typed funcref import");
                    }
                    if (req.type_idx >= wasm_mod.types.len) {
                        return failWithTrap(trap_out, "invalid typed funcref global import");
                    }
                    const expected_ft = wasm_mod.types[req.type_idx];
                    const src_mod = src_owner.interp_inst.?.module;
                    if (src_tidx >= src_mod.types.len or !std.mem.eql(core_types.ValType, src_mod.types[src_tidx].params, expected_ft.params) or !std.mem.eql(core_types.ValType, src_mod.types[src_tidx].results, expected_ft.results)) {
                        return failWithTrap(trap_out, "typed funcref global signature mismatch");
                    }
                }
                if (req.val_type.isFuncRef() and glb_obj.ref_value != null) {
                    if (glb_obj.core_global.source_module == null) {
                        return failWithTrap(trap_out, "incompatible funcref global import provenance");
                    }
                }
                try retainImport(&retained, ext);
                try global_imports.append(alloc(), glb_obj.core_global);
            },
            .tag => return failWithTrap(trap_out, "tag imports are not supported in wasm-c-api"),
        }
    }

    var wasi_state: ?*wasi_mod.WasiProcessState = null;
    errdefer if (wasi_state) |ws| ws.deinit();
    if (bound_wasi_inst) |wi| {
        wi.process_state.retain();
        wasi_state = wi.process_state;
    } else if (needs_auto_wasi) {
        if (auto_wasi_cfg) |cfg| {
            wasi_state = cfg.buildProcessState() catch |err| {
                var buf: [160]u8 = undefined;
                const msg = std.fmt.bufPrint(&buf, "wasi init failed: {s}", .{@errorName(err)}) catch "wasi init failed";
                return failWithTrap(trap_out, msg);
            };
        }
    }

    const import_ctx = interp_instance.ImportContext{
        .memories = mem_imports.items,
        .tables = table_imports.items,
        .globals = global_imports.items,
        .cross_instance_mask = cross_mask,
    };

    const table_snapshots: [][]core_types.TableElement = if (table_imports.items.len > 0)
        try alloc().alloc([]core_types.TableElement, table_imports.items.len)
    else
        &.{};
    var snapped_count: usize = 0;
    defer {
        for (table_snapshots[0..snapped_count]) |snapshot| {
            if (snapshot.len > 0) alloc().free(snapshot);
        }
        if (table_snapshots.len > 0) alloc().free(table_snapshots);
    }
    for (table_imports.items, 0..) |table, i| {
        table_snapshots[i] = if (table.elements.len > 0)
            try alloc().dupe(core_types.TableElement, table.elements)
        else
            &.{};
        snapped_count += 1;
    }

    const core_inst = interp_instance.instantiateWithOptions(wasm_mod, alloc(), .{
        .import_ctx = import_ctx,
        .defer_start = true,
    }) catch |err| {
        for (table_imports.items, table_snapshots) |table, snapshot| {
            if (snapshot.len == table.elements.len and snapshot.len > 0) {
                @memcpy(table.elements, snapshot);
            }
        }
        return failWithTrap(trap_out, @errorName(err));
    };
    var core_inst_transferred = false;
    errdefer if (!core_inst_transferred) interp_instance.destroy(core_inst);

    for (core_inst.memories) |m| clampMemorySandbox(m, max_mem_cap);
    for (core_inst.tables) |t| clampTableSandbox(t, max_tbl_cap);

    if (host_entries.len > 0) {
        interp_instance.attachHostFuncEntries(core_inst, host_entries);
        host_entries_transferred = true;
    }

    if (wasi_state) |ws| {
        core_inst.attachProcessState(ws.processStateRef());
    }

    const obj = try alloc().create(InstanceObj);
    mod.header.retain();
    if (bound_wasi_inst) |wi| wi.retain();
    obj.* = .{
        .header = c.RefHeader.init(.instance, InstanceObj.destroyHdr, null),
        .store = store,
        .module = mod,
        .backend = mod.backend,
        .interp_inst = core_inst,
        .wasi_state = wasi_state,
        .wasi_instance = bound_wasi_inst,
        .retained_imports = retained,
    };
    core_inst_transferred = true;
    wasi_state = null;
    retained = .empty;
    errdefer obj.header.release();

    // Retain in store BEFORE running `(start)` so active element segments
    // already written into imported tables remain live even if `(start)` traps,
    // and host callbacks during `(start)` see `obj` in `interp_instance_map`.
    // On `(start)` failure, `errdefer obj.header.release()` drops only the
    // caller's handle while keeping the store's refcount live.
    store.retainInstanceWithBindings(obj, false, core_inst.tables, &.{}) catch |err| switch (err) {
        error.TableAlreadyBound => return failWithTrap(
            trap_out,
            "sharing a table between interpreter and AOT/JIT instances is unsupported",
        ),
        error.OutOfMemory => return error.OutOfMemory,
    };
    instantiation_locked = false;
    store.instantiation_mutex.unlock();

    // Execute `(start)` now that host callbacks and WASI state are wired.
    if (wasm_mod.start_function) |start_idx| {
        const env = ExecEnv.create(core_inst, 4096, alloc()) catch return error.OutOfMemory;
        defer env.destroy();

        const fuel: ?u64 = if (store.engine.cfg.fuel > 0) store.engine.cfg.fuel else null;

        if (refs.takePendingHostTrap()) |stale| stale.header.release();
        interp.executeFunctionWithOptions(env, start_idx, .{ .fuel = fuel }) catch |err| {
            if (trap_out) |out| {
                if (refs.takePendingHostTrap()) |host_trap| {
                    out.* = host_trap.asC();
                } else if (obj.wasi_state != null and obj.wasi_state.?.getExitCode() != null) {
                    const code = obj.wasi_state.?.getExitCode().?;
                    store.recordWasiExitCode(code);
                    var buf: [64]u8 = undefined;
                    const msg = std.fmt.bufPrint(&buf, "wasi proc_exit({d})", .{code}) catch "wasi proc_exit";
                    out.* = if (refs.TrapObj.create(msg)) |t| t.asC() else null;
                } else {
                    out.* = if (refs.TrapObj.create(func_mod.trapMessageForInterpError(err))) |t| t.asC() else null;
                }
            } else {
                if (refs.takePendingHostTrap()) |ht| ht.header.release();
            }
            return error.Failed;
        };
    }

    return obj;
}

fn instantiateAotImpl(
    store: *engine.StoreObj,
    mod: *module_mod.ModuleObj,
    explicit_wasi_cfg: ?*const wasi_api.WasiConfigObj,
    imports_opt: ?*const c.WasmExternVec,
    trap_out: ?*?*c.WasmTrap,
) InstError!*InstanceObj {
    if (comptime !config.aot) return failWithTrap(trap_out, "AOT backend not enabled");
    store.instantiation_mutex.lock();
    var instantiation_locked = true;
    defer if (instantiation_locked) store.instantiation_mutex.unlock();
    const aot_mod = &(mod.aot_module.?);

    const max_mem_cap = store.engine.cfg.max_memory_pages;
    if (max_mem_cap > 0) {
        for (aot_mod.memories) |mt| {
            if (mt.limits.min > max_mem_cap) {
                return failWithTrap(trap_out, "memory size exceeds configured max_memory_pages");
            }
        }
    }
    const max_tbl_cap = store.engine.cfg.max_table_elements;
    if (max_tbl_cap > 0) {
        for (aot_mod.tables) |tt| {
            if (tt.limits.min > max_tbl_cap) {
                return failWithTrap(trap_out, "table size exceeds configured max_table_elements");
            }
        }
    }

    const supplied_slice: []const ?*c.WasmExtern = if (imports_opt) |iv| iv.slice() else &.{};
    const auto_wasi_cfg = explicit_wasi_cfg orelse store.wasi_config;

    const tbl_overrides: []?*core_types.TableInstance = if (aot_mod.imported_tables.len > 0)
        try alloc().alloc(?*core_types.TableInstance, aot_mod.imported_tables.len)
    else
        &.{};
    defer if (tbl_overrides.len > 0) alloc().free(tbl_overrides);
    if (tbl_overrides.len > 0) @memset(tbl_overrides, null);

    const mem_overrides: []?*core_types.MemoryInstance = if (aot_mod.imported_memories.len > 0)
        try alloc().alloc(?*core_types.MemoryInstance, aot_mod.imported_memories.len)
    else
        &.{};
    defer if (mem_overrides.len > 0) alloc().free(mem_overrides);
    if (mem_overrides.len > 0) @memset(mem_overrides, null);

    const glb_overrides: []?*core_types.GlobalInstance = if (aot_mod.imported_globals.len > 0)
        try alloc().alloc(?*core_types.GlobalInstance, aot_mod.imported_globals.len)
    else
        &.{};
    defer if (glb_overrides.len > 0) alloc().free(glb_overrides);
    if (glb_overrides.len > 0) @memset(glb_overrides, null);

    const fn_overrides: []?*const anyopaque = if (aot_mod.import_function_count > 0)
        try alloc().alloc(?*const anyopaque, aot_mod.import_function_count)
    else
        &.{};
    defer if (fn_overrides.len > 0) alloc().free(fn_overrides);
    if (fn_overrides.len > 0) @memset(fn_overrides, null);

    var imported_table_objs: std.ArrayListUnmanaged(*externs.TableObj) = .empty;
    defer imported_table_objs.deinit(alloc());

    var retained: std.ArrayListUnmanaged(*c.WasmExtern) = .empty;
    errdefer {
        for (retained.items) |ext| refs.refDelete(ext);
        retained.deinit(alloc());
    }

    var bound_wasi_inst: ?*wasi_api.WasiInstanceObj = null;
    var needs_auto_wasi = explicit_wasi_cfg != null;
    var fn_idx: usize = 0;
    var tbl_idx: usize = 0;
    var mem_idx: usize = 0;
    var glb_idx: usize = 0;

    for (aot_mod.imports, 0..) |imp, i| {
        const supplied: ?*c.WasmExtern = if (i < supplied_slice.len) supplied_slice[i] else null;
        switch (imp.kind) {
            .function => {
                if (imp.func_type_idx >= aot_mod.func_types.len) {
                    return failWithTrap(trap_out, "invalid function import type index");
                }
                const expected_ft = aot_mod.func_types[imp.func_type_idx];

                if (supplied) |ext| {
                    const fn_obj = func_mod.FuncObj.fromExtern(ext) orelse
                        return failWithTrap(trap_out, "incompatible import type: expected function");
                    if (fn_obj.store != store) return failWithTrap(trap_out, "function import belongs to a different store");
                    if (!fn_obj.func_type.funcMatches(expected_ft.params, expected_ft.results)) {
                        return failWithTrap(trap_out, "incompatible function import signature");
                    }
                    try retainImport(&retained, ext);

                    switch (fn_obj.variant) {
                        .wasi => |w| {
                            if (bound_wasi_inst == null) bound_wasi_inst = w.wasi_instance;
                            fn_overrides[fn_idx] = wasi_api.resolveAotWasiFn(w.field_name) orelse
                                return failWithTrap(trap_out, "unsupported AOT WASI import");
                        },
                        else => {
                            const effective_args = expected_ft.params.len + @intFromBool(expected_ft.results.len > 1);
                            if (effective_args > 15 or expected_ft.results.len > 16) {
                                return failWithTrap(trap_out, "host function signature exceeds AOT trampoline limit (max 15 args)");
                            }
                            const stub = store.allocStoreDirectCallback(
                                fn_obj,
                                .{
                                    .param_types = expected_ft.params,
                                    .result_types = expected_ft.results,
                                    .has_retptr = expected_ft.results.len > 1,
                                },
                                &func_mod.aotHostCallbackAdapter,
                                &func_mod.aotHostCallbackAdapterWide,
                                imp.module_name,
                                imp.field_name,
                            ) catch |err| {
                                return failWithTrap(trap_out, switch (err) {
                                    error.SignatureTooWide => "host function signature exceeds AOT trampoline limit",
                                    error.OutOfTrampolineSlots => "AOT host trampoline pool exhausted",
                                    error.PoolUnavailable => "AOT host trampoline pool unavailable on this target",
                                    error.OutOfMemory => return error.OutOfMemory,
                                });
                            };
                            fn_overrides[fn_idx] = stub;
                        },
                    }
                } else if (auto_wasi_cfg != null and wasi_api.isWasiModuleName(imp.module_name)) {
                    fn_overrides[fn_idx] = wasi_api.resolveAotWasiFn(imp.field_name) orelse
                        return failWithTrap(trap_out, "unresolved AOT WASI import");
                    needs_auto_wasi = true;
                } else {
                    return failWithTrap(trap_out, "missing function import");
                }
                fn_idx += 1;
            },
            .table => {
                const ext = supplied orelse return failWithTrap(trap_out, "missing table import");
                const tbl_obj = externs.TableObj.fromExtern(ext) orelse
                    return failWithTrap(trap_out, "incompatible import type: expected table");
                if (tbl_obj.store != store) return failWithTrap(trap_out, "table import belongs to a different store");
                const req = aot_mod.imported_tables[tbl_idx];
                if (max_tbl_cap > 0 and tbl_obj.core_table.elements.len > max_tbl_cap) {
                    return failWithTrap(trap_out, "imported table exceeds max_table_elements");
                }
                if (!valTypeKindMatches(tbl_obj.core_table.table_type.elem_type, req.elem_type) or
                    !limitsCompatible(
                        tbl_obj.core_table.elements.len,
                        tbl_obj.core_table.table_type.limits.max,
                        req.min,
                        if (req.max) |m| @as(u64, m) else null,
                    ))
                {
                    return failWithTrap(trap_out, "incompatible table import type or limits");
                }
                // Fail closed on multi-instance shared AOT tables (protects
                // against cross-instance raw elem-segment VmCtx confusion and
                // unsubscribed guest `table.grow` UAF).
                if (store.findAotTableOwner(tbl_obj.core_table) != null) {
                    return failWithTrap(trap_out, "sharing a table across multiple AOT/JIT instances is unsupported");
                }
                if (store.hasInterpTableBinding(tbl_obj.core_table)) {
                    return failWithTrap(trap_out, "sharing a table between interpreter and AOT/JIT instances is unsupported");
                }
                for (tbl_overrides[0..tbl_idx]) |prev| {
                    if (prev == tbl_obj.core_table) {
                        return failWithTrap(trap_out, "duplicate table import in AOT/JIT instance is unsupported");
                    }
                }
                try retainImport(&retained, ext);
                try imported_table_objs.append(alloc(), tbl_obj);
                tbl_overrides[tbl_idx] = tbl_obj.core_table;
                tbl_idx += 1;
            },
            .memory => {
                const ext = supplied orelse return failWithTrap(trap_out, "missing memory import");
                const mem_obj = externs.MemoryObj.fromExtern(ext) orelse
                    return failWithTrap(trap_out, "incompatible import type: expected memory");
                if (mem_obj.store != store) return failWithTrap(trap_out, "memory import belongs to a different store");
                const req = aot_mod.imported_memories[mem_idx];
                if (max_mem_cap > 0 and mem_obj.core_memory.pageCount() > max_mem_cap) {
                    return failWithTrap(trap_out, "imported memory exceeds max_memory_pages");
                }
                if (!limitsCompatible(
                    mem_obj.core_memory.pageCount(),
                    mem_obj.core_memory.memory_type.limits.max,
                    req.min,
                    if (req.max) |m| @as(u64, m) else null,
                )) {
                    return failWithTrap(trap_out, "incompatible memory import limits");
                }
                try retainImport(&retained, ext);
                mem_overrides[mem_idx] = mem_obj.core_memory;
                mem_idx += 1;
            },
            .global => {
                const ext = supplied orelse return failWithTrap(trap_out, "missing global import");
                const glb_obj = externs.GlobalObj.fromExtern(ext) orelse
                    return failWithTrap(trap_out, "incompatible import type: expected global");
                if (glb_obj.store != store) return failWithTrap(trap_out, "global import belongs to a different store");
                const req = aot_mod.imported_globals[glb_idx];
                const req_mut: core_types.GlobalType.Mutability = if (req.mutable) .mutable else .immutable;
                if (glb_obj.core_global.global_type.mutability != req_mut or
                    !valTypeKindMatches(glb_obj.core_global.global_type.val_type, req.val_type))
                {
                    return failWithTrap(trap_out, "incompatible global import type");
                }
                if (req.val_type.isFuncRef()) {
                    if (globalHasNonNullFuncRef(glb_obj)) {
                        return failWithTrap(trap_out, "non-null cross-instance funcref global import is unsupported in AOT");
                    }
                    if (req.mutable and store.hasAnyAotGlobalBinding(glb_obj.core_global)) {
                        return failWithTrap(trap_out, "sharing a mutable funcref global across multiple AOT instances is unsupported");
                    }
                }
                try retainImport(&retained, ext);
                glb_overrides[glb_idx] = glb_obj.core_global;
                glb_idx += 1;
            },
            .tag => return failWithTrap(trap_out, "tag imports are not supported in wasm-c-api"),
        }
    }

    var wasi_state: ?*wasi_mod.WasiProcessState = null;
    errdefer if (wasi_state) |ws| ws.deinit();
    if (bound_wasi_inst) |wi| {
        wi.process_state.retain();
        wasi_state = wi.process_state;
    } else if (needs_auto_wasi) {
        if (auto_wasi_cfg) |cfg| {
            wasi_state = cfg.buildProcessState() catch |err| {
                var buf: [160]u8 = undefined;
                const msg = std.fmt.bufPrint(&buf, "wasi init failed: {s}", .{@errorName(err)}) catch "wasi init failed";
                return failWithTrap(trap_out, msg);
            };
        }
    }

    const aot_inst = aot_runtime.instantiateWithOverrides(
        aot_mod,
        alloc(),
        tbl_overrides,
        mem_overrides,
        glb_overrides,
        fn_overrides,
        &.{},
    ) catch |err| {
        return failWithTrap(trap_out, @errorName(err));
    };
    var aot_inst_transferred = false;
    errdefer if (!aot_inst_transferred) aot_runtime.destroy(aot_inst);

    for (aot_inst.memories) |m| clampMemorySandbox(m, max_mem_cap);
    for (aot_inst.tables) |t| clampTableSandbox(t, max_tbl_cap);

    if (wasi_state) |ws| {
        aot_inst.attachProcessState(ws.processStateRef());
    }

    const obj = try alloc().create(InstanceObj);
    mod.header.retain();
    if (bound_wasi_inst) |wi| wi.retain();
    obj.* = .{
        .header = c.RefHeader.init(.instance, InstanceObj.destroyHdr, null),
        .store = store,
        .module = mod,
        .backend = mod.backend,
        .aot_inst = aot_inst,
        .wasi_state = wasi_state,
        .wasi_instance = bound_wasi_inst,
        .retained_imports = retained,
    };
    aot_inst_transferred = true;
    wasi_state = null;
    retained = .empty;
    errdefer obj.header.release();

    const TableSnapshot = struct {
        table: *core_types.TableInstance,
        elements: []core_types.TableElement,
        native_backing: []usize,
        type_backing: []u32,

        fn destroy(self: *@This()) void {
            if (self.elements.len > 0) alloc().free(self.elements);
            if (self.native_backing.len > 0) alloc().free(self.native_backing);
            if (self.type_backing.len > 0) alloc().free(self.type_backing);
            self.* = undefined;
        }

        fn restore(self: *@This()) void {
            self.table.mutex.lock();
            defer self.table.mutex.unlock();
            if (self.elements.len == self.table.elements.len and self.elements.len > 0) {
                @memcpy(self.table.elements, self.elements);
            }
            if (self.table.native_backing.len > 0) alloc().free(self.table.native_backing);
            if (self.table.type_backing.len > 0) alloc().free(self.table.type_backing);
            self.table.native_backing = self.native_backing;
            self.table.type_backing = self.type_backing;
            self.native_backing = &.{};
            self.type_backing = &.{};
        }
    };

    var table_snapshots: std.ArrayListUnmanaged(TableSnapshot) = .empty;
    defer {
        for (table_snapshots.items) |*snapshot| snapshot.destroy();
        table_snapshots.deinit(alloc());
    }
    for (imported_table_objs.items) |table_obj| {
        var already_snapped = false;
        for (table_snapshots.items) |snapshot| {
            if (snapshot.table == table_obj.core_table) {
                already_snapped = true;
                break;
            }
        }
        if (already_snapped) continue;
        const table = table_obj.core_table;
        table.mutex.lock();
        defer table.mutex.unlock();
        const elements = try alloc().dupe(core_types.TableElement, table.elements);
        errdefer if (elements.len > 0) alloc().free(elements);
        const native_backing = try alloc().dupe(usize, table.native_backing);
        errdefer if (native_backing.len > 0) alloc().free(native_backing);
        const type_backing = try alloc().dupe(u32, table.type_backing);
        errdefer if (type_backing.len > 0) alloc().free(type_backing);
        try table_snapshots.append(alloc(), .{
            .table = table,
            .elements = elements,
            .native_backing = native_backing,
            .type_backing = type_backing,
        });
    }
    var table_state_committed = false;
    errdefer if (!table_state_committed) {
        for (table_snapshots.items) |*snapshot| snapshot.restore();
    };

    aot_runtime.mapCodeExecutable(aot_inst) catch |err| {
        return failWithTrap(trap_out, @errorName(err));
    };

    for (imported_table_objs.items) |tbl_obj| {
        if (!tbl_obj.syncRefSlotsToAotBacking()) {
            return failWithTrap(trap_out, "failed to bind pre-populated table entries for AOT");
        }
    }
    // Retain and bind before `(start)` so host callbacks observe live AOT
    // ownership and a trapping start cannot leave dangling table provenance.
    store.retainInstanceWithBindings(obj, true, aot_inst.tables, aot_inst.globals) catch |err| switch (err) {
        error.TableAlreadyBound => return failWithTrap(
            trap_out,
            "sharing a table across multiple AOT/JIT instances is unsupported",
        ),
        error.OutOfMemory => return error.OutOfMemory,
    };
    table_state_committed = true;
    instantiation_locked = false;
    store.instantiation_mutex.unlock();

    if (aot_mod.start_function) |start_idx| {
        if (refs.takePendingHostTrap()) |stale| stale.header.release();
        var empty_res: [0]aot_runtime.ScalarResult = .{};
        _ = aot_runtime.callFuncScalar(aot_inst, start_idx, &.{}, &.{}, &.{}, &empty_res) catch |err| {
            if (trap_out) |out| {
                if (refs.takePendingHostTrap()) |host_trap| {
                    out.* = host_trap.asC();
                } else if (obj.wasi_state != null and obj.wasi_state.?.getExitCode() != null) {
                    const code = obj.wasi_state.?.getExitCode().?;
                    store.recordWasiExitCode(code);
                    var buf: [64]u8 = undefined;
                    const msg = std.fmt.bufPrint(&buf, "wasi proc_exit({d})", .{code}) catch "wasi proc_exit";
                    out.* = if (refs.TrapObj.create(msg)) |t| t.asC() else null;
                } else {
                    const reason = aot_runtime.lastTrapReason(aot_inst);
                    out.* = if (refs.TrapObj.create(func_mod.trapMessageForAotError(reason, err))) |t| t.asC() else null;
                }
            } else {
                if (refs.takePendingHostTrap()) |ht| ht.header.release();
            }
            return error.Failed;
        };
    }

    return obj;
}

// ---------------------------------------------------------------------------
// Exported C API: wasm_instance_new & wasm_instance_exports
// ---------------------------------------------------------------------------

pub export fn wasm_instance_new(
    store_ptr: ?*c.WasmStore,
    mod_ptr: ?*const c.WasmModule,
    imports: ?*const c.WasmExternVec,
    trap_out: ?*?*c.WasmTrap,
) callconv(.c) ?*c.WasmInstance {
    if (trap_out) |t| t.* = null;
    const store = engine.StoreObj.fromC(store_ptr) orelse {
        _ = failWithTrap(trap_out, "null store") catch {};
        return null;
    };
    const mod: *module_mod.ModuleObj = @constCast(module_mod.ModuleObj.fromCConst(mod_ptr) orelse {
        _ = failWithTrap(trap_out, "null module") catch {};
        return null;
    });
    const inst = instantiateModule(store, mod, null, imports, trap_out) orelse return null;
    return inst.asC();
}

pub export fn wasm_instance_exports(
    inst_ptr: ?*const c.WasmInstance,
    out: ?*c.WasmExternVec,
) callconv(.c) void {
    const dst = out orelse return;
    dst.* = .{};
    const inst: *InstanceObj = @constCast(InstanceObj.fromCConst(inst_ptr) orelse return);

    if (comptime config.interp) {
        if (inst.interp_inst) |ii| {
            const exps = ii.module.exports;
            if (exps.len == 0) return;
            const buf = alloc().alloc(?*c.WasmExtern, exps.len) catch return;
            var count: usize = 0;
            for (exps) |exp| {
                const ext_opt: ?*c.WasmExtern = switch (exp.kind) {
                    .function => if (inst.createExportedFunc(exp.index)) |f| @ptrCast(f) else null,
                    .global => if (exp.index < ii.globals.len)
                        if (externs.GlobalObj.wrapCore(inst.store, ii.globals[exp.index], inst, null)) |g| @ptrCast(g) else null
                    else
                        null,
                    .table => if (exp.index < ii.tables.len)
                        if (externs.TableObj.wrapCore(inst.store, ii.tables[exp.index], inst)) |t| @ptrCast(t) else null
                    else
                        null,
                    .memory => if (exp.index < ii.memories.len)
                        if (externs.MemoryObj.wrapCore(inst.store, ii.memories[exp.index])) |m| @ptrCast(m) else null
                    else
                        null,
                    .tag => null,
                };
                buf[count] = ext_opt;
                count += 1;
            }
            dst.* = .{ .size = count, .data = buf.ptr };
            return;
        }
    }

    if (comptime config.aot) {
        if (inst.aot_inst) |ai| {
            const exps = ai.module.exports;
            if (exps.len == 0) return;
            const buf = alloc().alloc(?*c.WasmExtern, exps.len) catch return;
            var count: usize = 0;
            for (exps) |exp| {
                const ext_opt: ?*c.WasmExtern = switch (exp.kind) {
                    .function => if (inst.createExportedFunc(exp.index)) |f| @ptrCast(f) else null,
                    .global => if (exp.index < ai.globals.len)
                        if (externs.GlobalObj.wrapCore(inst.store, ai.globals[exp.index], inst, exp.index)) |g| @ptrCast(g) else null
                    else
                        null,
                    .table => if (exp.index < ai.tables.len)
                        if (externs.TableObj.wrapCore(inst.store, ai.tables[exp.index], inst)) |t| @ptrCast(t) else null
                    else
                        null,
                    .memory => if (exp.index < ai.memories.len)
                        if (externs.MemoryObj.wrapCore(inst.store, ai.memories[exp.index])) |m| @ptrCast(m) else null
                    else
                        null,
                    .tag => null,
                };
                buf[count] = ext_opt;
                count += 1;
            }
            dst.* = .{ .size = count, .data = buf.ptr };
        }
    }
}
