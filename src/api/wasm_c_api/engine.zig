//! Runtime environment objects for `wasm.h`:
//! `wasm_config_t`, `wasm_engine_t`, and `wasm_store_t`.
//!
//! Per standard `wasm-c-api` semantics, `StoreObj` owns the runtime lifetime of
//! instantiated `InstanceObj`s and direct-callback trampoline slots/targets
//! until `wasm_store_delete`, while deleting C handles (`wasm_instance_delete`,
//! `wasm_table_delete`, `wasm_extern_vec_delete`) only drops handle references.

const std = @import("std");
const config = @import("../../config.zig");
const core_types = @import("../../runtime/common/types.zig");
const platform = @import("../../platform/platform.zig");
const c = @import("c_types.zig");
const refs = @import("refs.zig");
const wasi_api = @import("wasi.zig");
const func_mod = @import("func.zig");
const instance_mod = @import("instance.zig");
const aot_runtime = @import("../../runtime/aot/runtime.zig");
const host_trampolines = @import("../../runtime/aot/host_trampolines.zig");

const alloc = c.allocator;

// ---------------------------------------------------------------------------
// ConfigData & ConfigObj
// ---------------------------------------------------------------------------

pub const ConfigData = struct {
    backend: c.WamrBackend = .auto,
    fuel: u64 = 0,
    max_memory_pages: u32 = 0,
    max_table_elements: u32 = 0,
};

pub const ConfigObj = struct {
    data: ConfigData = .{},

    pub fn create() ?*ConfigObj {
        const obj = alloc().create(ConfigObj) catch return null;
        obj.* = .{};
        return obj;
    }

    pub fn destroy(self: *ConfigObj) void {
        alloc().destroy(self);
    }

    pub fn fromC(ptr: ?*c.WasmConfig) ?*ConfigObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }
};

// ---------------------------------------------------------------------------
// EngineObj
// ---------------------------------------------------------------------------

pub const EngineObj = struct {
    ref_count: std.atomic.Value(usize),
    cfg: ConfigData,

    pub fn create(cfg: ConfigData) ?*EngineObj {
        // Fail closed: fuel metering is only implemented on the interpreter
        // backend. Explicitly requesting AOT or JIT with non-zero fuel must
        // not silently ignore the fuel limit.
        if (cfg.fuel > 0 and (cfg.backend == .aot or cfg.backend == .jit)) {
            return null;
        }
        const obj = alloc().create(EngineObj) catch return null;
        obj.* = .{
            .ref_count = std.atomic.Value(usize).init(1),
            .cfg = cfg,
        };
        return obj;
    }

    pub fn retain(self: *EngineObj) void {
        _ = self.ref_count.fetchAdd(1, .monotonic);
    }

    pub fn release(self: *EngineObj) void {
        if (self.ref_count.fetchSub(1, .acq_rel) == 1) {
            alloc().destroy(self);
        }
    }

    pub fn fromC(ptr: ?*c.WasmEngine) ?*EngineObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }
};

// ---------------------------------------------------------------------------
// StoreObj
// ---------------------------------------------------------------------------

pub const AotTableBinding = struct {
    table: *core_types.TableInstance,
    instance: *instance_mod.InstanceObj,
};

pub const AotTableBindingInfo = struct {
    count: usize = 0,
    sole_owner: ?*instance_mod.InstanceObj = null,
};

pub const AotGlobalBinding = struct {
    global: *core_types.GlobalInstance,
    instance: *instance_mod.InstanceObj,
};

pub const InterpTableBinding = struct {
    table: *core_types.TableInstance,
    instance: *instance_mod.InstanceObj,
};

pub const DirectStubKey = struct {
    func: *func_mod.FuncObj,
    wide: bool,
};

const RetainInstanceError = error{ OutOfMemory, TableAlreadyBound };

pub const StoreObj = struct {
    engine: *EngineObj,
    wasi_config: ?*wasi_api.WasiConfigObj = null,
    last_wasi_exit_code: ?u32 = null,
    /// Table mapping 1-based non-zero handles (`idx + 1`) to retained C
    /// `wasm_ref_t*` values for `externref` interop across interpreter/AOT.
    externrefs: std.ArrayListUnmanaged(?*c.WasmRef) = .empty,
    /// Store-owned live instances retained until `StoreObj.destroy()` so
    /// shared tables, cross-instance calls, and indirect calls never UAF when
    /// an embedder drops a `wasm_instance_t*` or `wasm_table_t*` handle early.
    retained_instances: std.ArrayListUnmanaged(*instance_mod.InstanceObj) = .empty,
    /// Non-owning subset of `retained_instances` backed by AOT/JIT, used by
    /// `wasm_table_grow` and `wasm_global_set` to refresh live AOT VmCtx state.
    live_aot_instances: std.ArrayListUnmanaged(*instance_mod.InstanceObj) = .empty,
    /// Tracks every AOT instance bound to each `TableInstance`.
    aot_table_bindings: std.ArrayListUnmanaged(AotTableBinding) = .empty,
    /// Tracks every AOT instance bound to each `GlobalInstance` (for strict
    /// funcref global provenance enforcement).
    aot_global_bindings: std.ArrayListUnmanaged(AotGlobalBinding) = .empty,
    /// Tracks interpreter-bound tables so mixed interpreter/AOT sharing can
    /// fail closed until guest mutations synchronize AOT backing.
    interp_table_bindings: std.ArrayListUnmanaged(InterpTableBinding) = .empty,
    /// Retains every `FuncObj` targeted by a store-lived direct-callback
    /// trampoline slot until after all instances and the trampoline pool are
    /// torn down in `StoreObj.destroy()`.
    retained_trampoline_funcs: std.ArrayListUnmanaged(*func_mod.FuncObj) = .empty,
    /// Caches one immutable direct-callback stub per `(*FuncObj, wide)` so
    /// repeated `wasm_table_set` / `wasm_table_grow(tbl, 5000, host_fn)` share
    /// a single trampoline slot.
    direct_stub_cache: std.AutoHashMapUnmanaged(DirectStubKey, *const anyopaque) = .empty,
    /// Store-retained C API functions referenced from shared table elements.
    c_api_funcrefs: std.ArrayListUnmanaged(*func_mod.FuncObj) = .empty,
    /// O(1) lookup from interpreter `*ModuleInstance` to owning `*InstanceObj`.
    interp_instance_map: if (config.interp)
        std.AutoHashMapUnmanaged(*core_types.ModuleInstance, *instance_mod.InstanceObj)
    else
        void = if (config.interp) .empty else {},
    instantiation_mutex: platform.Mutex = .init,
    state_mutex: platform.Mutex = .init,
    pool_mutex: platform.Mutex = .init,
    trampoline_pool: if (config.aot) ?*host_trampolines.TrampolinePool else void =
        if (config.aot) null else {},

    pub fn create(eng: *EngineObj) ?*StoreObj {
        const obj = alloc().create(StoreObj) catch return null;
        eng.retain();
        obj.* = .{
            .engine = eng,
        };
        return obj;
    }

    pub fn destroy(self: *StoreObj) void {
        // 1. Destroy all store-retained instances first so no guest code can
        //    execute against trampolines or host callbacks during teardown.
        self.live_aot_instances.clearRetainingCapacity();
        for (self.retained_instances.items) |inst| {
            inst.registered_in_store = false;
            inst.header.release();
        }
        self.retained_instances.deinit(alloc());
        self.live_aot_instances.deinit(alloc());
        self.aot_table_bindings.deinit(alloc());
        self.aot_global_bindings.deinit(alloc());
        self.interp_table_bindings.deinit(alloc());
        self.direct_stub_cache.deinit(alloc());
        for (self.c_api_funcrefs.items) |fn_obj| fn_obj.header.release();
        self.c_api_funcrefs.deinit(alloc());
        if (comptime config.interp) {
            self.interp_instance_map.deinit(alloc());
        }

        // 2. Unmap and unregister the trampoline pool before freeing callback targets.
        if (comptime config.aot) {
            if (self.trampoline_pool) |pool| {
                pool.deinit(alloc());
                alloc().destroy(pool);
                self.trampoline_pool = null;
            }
        }

        // 3. Release store-retained trampoline FuncObjs (runs host finalizers).
        for (self.retained_trampoline_funcs.items) |fn_obj| {
            fn_obj.header.release();
        }
        self.retained_trampoline_funcs.deinit(alloc());

        // 4. Tear down WASI config, externref table, and engine ref.
        if (self.wasi_config) |wc| {
            wc.destroy();
            self.wasi_config = null;
        }
        for (self.externrefs.items) |maybe_ref| {
            if (maybe_ref) |r| refs.refDelete(r);
        }
        self.externrefs.deinit(alloc());
        self.engine.release();
        alloc().destroy(self);
    }

    pub fn fromC(ptr: ?*c.WasmStore) ?*StoreObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromCConst(ptr: ?*const c.WasmStore) ?*const StoreObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn setWasiConfig(self: *StoreObj, cfg: ?*wasi_api.WasiConfigObj) void {
        if (self.wasi_config) |old| old.destroy();
        self.wasi_config = cfg;
    }

    pub fn recordWasiExitCode(self: *StoreObj, code: u32) void {
        self.last_wasi_exit_code = code;
    }

    /// Atomically retain an instance and publish all backend bindings. Every
    /// fallible reservation happens before the first ownership mutation.
    pub fn retainInstanceWithBindings(
        self: *StoreObj,
        inst: *instance_mod.InstanceObj,
        is_aot: bool,
        tables: []const *core_types.TableInstance,
        globals: []const *core_types.GlobalInstance,
    ) RetainInstanceError!void {
        self.state_mutex.lock();
        defer self.state_mutex.unlock();

        for (tables) |table| {
            if (is_aot) {
                if (comptime config.interp) {
                    for (self.interp_table_bindings.items) |binding| {
                        if (binding.table == table) return error.TableAlreadyBound;
                    }
                }
            } else {
                for (self.aot_table_bindings.items) |binding| {
                    if (binding.table == table) return error.TableAlreadyBound;
                }
            }
        }

        try self.retained_instances.ensureUnusedCapacity(alloc(), 1);
        if (is_aot) {
            try self.live_aot_instances.ensureUnusedCapacity(alloc(), 1);
            try self.aot_table_bindings.ensureUnusedCapacity(alloc(), tables.len);
            try self.aot_global_bindings.ensureUnusedCapacity(alloc(), globals.len);
        } else if (comptime config.interp) {
            try self.interp_table_bindings.ensureUnusedCapacity(alloc(), tables.len);
            try self.interp_instance_map.ensureUnusedCapacity(alloc(), 1);
        }

        inst.header.retain();
        self.retained_instances.appendAssumeCapacity(inst);
        if (is_aot) {
            self.live_aot_instances.appendAssumeCapacity(inst);
            for (tables) |table| {
                var found = false;
                for (self.aot_table_bindings.items) |binding| {
                    if (binding.table == table and binding.instance == inst) {
                        found = true;
                        break;
                    }
                }
                if (!found) self.aot_table_bindings.appendAssumeCapacity(.{
                    .table = table,
                    .instance = inst,
                });
            }
            for (globals) |global| {
                var found = false;
                for (self.aot_global_bindings.items) |binding| {
                    if (binding.global == global and binding.instance == inst) {
                        found = true;
                        break;
                    }
                }
                if (!found) self.aot_global_bindings.appendAssumeCapacity(.{
                    .global = global,
                    .instance = inst,
                });
            }
        } else if (comptime config.interp) {
            if (inst.interp_inst) |ii| {
                self.interp_instance_map.putAssumeCapacity(ii, inst);
            }
            for (tables) |table| {
                var found = false;
                for (self.interp_table_bindings.items) |binding| {
                    if (binding.table == table and binding.instance == inst) {
                        found = true;
                        break;
                    }
                }
                if (!found) self.interp_table_bindings.appendAssumeCapacity(.{
                    .table = table,
                    .instance = inst,
                });
            }
        }
        inst.registered_in_store = true;
    }

    /// O(1) lookup of the `InstanceObj` owning an interpreter `ModuleInstance`.
    pub fn findInterpInstance(self: *StoreObj, mod_inst: *const core_types.ModuleInstance) ?*instance_mod.InstanceObj {
        if (comptime !config.interp) return null;
        self.state_mutex.lock();
        defer self.state_mutex.unlock();
        return self.interp_instance_map.get(@constCast(mod_inst));
    }

    pub fn aotTableBindingInfo(self: *StoreObj, core_table: *const core_types.TableInstance) AotTableBindingInfo {
        self.state_mutex.lock();
        defer self.state_mutex.unlock();
        var result: AotTableBindingInfo = .{};
        for (self.aot_table_bindings.items) |binding| {
            if (binding.table != core_table) continue;
            result.count += 1;
            result.sole_owner = if (result.count == 1) binding.instance else null;
        }
        return result;
    }

    pub fn findAotInstance(self: *StoreObj, aot_inst: *const aot_runtime.AotInstance) ?*instance_mod.InstanceObj {
        if (comptime !config.aot) return null;
        self.state_mutex.lock();
        defer self.state_mutex.unlock();
        for (self.live_aot_instances.items) |inst| {
            if (inst.aot_inst == aot_inst) return inst;
        }
        return null;
    }

    pub fn internCApiFuncref(self: *StoreObj, fn_obj: *func_mod.FuncObj) ?u32 {
        self.state_mutex.lock();
        defer self.state_mutex.unlock();
        for (self.c_api_funcrefs.items, 0..) |existing, i| {
            if (existing == fn_obj) return @intCast(i + 1);
        }
        fn_obj.header.retain();
        self.c_api_funcrefs.append(alloc(), fn_obj) catch {
            fn_obj.header.release();
            return null;
        };
        return @intCast(self.c_api_funcrefs.items.len);
    }

    pub fn lookupCApiFuncrefCopy(self: *StoreObj, handle: u32) ?*c.WasmRef {
        self.state_mutex.lock();
        defer self.state_mutex.unlock();
        if (handle == 0 or handle > self.c_api_funcrefs.items.len) return null;
        return @ptrCast(refs.refCopy(@ptrCast(self.c_api_funcrefs.items[handle - 1])));
    }

    pub fn findDirectStubFuncCopy(self: *StoreObj, addr: usize) ?*c.WasmRef {
        self.state_mutex.lock();
        defer self.state_mutex.unlock();
        var it = self.direct_stub_cache.iterator();
        while (it.next()) |entry| {
            if (@intFromPtr(entry.value_ptr.*) == addr) {
                return @ptrCast(refs.refCopy(@ptrCast(entry.key_ptr.func)));
            }
        }
        return null;
    }

    pub fn hasInterpTableBinding(self: *StoreObj, core_table: *const core_types.TableInstance) bool {
        self.state_mutex.lock();
        defer self.state_mutex.unlock();
        for (self.interp_table_bindings.items) |b| {
            if (b.table == core_table) return true;
        }
        return false;
    }

    pub fn hasAnyAotGlobalBinding(self: *StoreObj, core_global: *const core_types.GlobalInstance) bool {
        self.state_mutex.lock();
        defer self.state_mutex.unlock();
        for (self.aot_global_bindings.items) |b| {
            if (b.global == core_global) return true;
        }
        return false;
    }

    pub fn aotGlobalBindingAt(
        self: *StoreObj,
        core_global: *const core_types.GlobalInstance,
        ordinal: usize,
    ) ?*instance_mod.InstanceObj {
        self.state_mutex.lock();
        defer self.state_mutex.unlock();
        var current: usize = 0;
        for (self.aot_global_bindings.items) |binding| {
            if (binding.global != core_global) continue;
            if (current == ordinal) return binding.instance;
            current += 1;
        }
        return null;
    }

    /// Check whether setting a non-null `funcref` (`fn_obj`) into `core_global`
    /// is sound with respect to every AOT instance bound to `core_global`.
    /// Returns `false` if any bound AOT instance differs from `fn_obj`'s owner
    /// (preventing cross-instance VmCtx confusion or host-pointer leaks).
    pub fn isGlobalFuncrefAllowed(
        self: *StoreObj,
        core_global: *const core_types.GlobalInstance,
        direct_owner: ?*instance_mod.InstanceObj,
        fn_obj: *const func_mod.FuncObj,
    ) bool {
        if (comptime !config.aot) return true;
        const fn_owner = fn_obj.ownerInstance();
        if (direct_owner) |owner| {
            if (owner.aot_inst != null) {
                if (fn_obj.variant != .aot_export or fn_owner != owner) return false;
            }
        }
        self.state_mutex.lock();
        defer self.state_mutex.unlock();
        for (self.aot_global_bindings.items) |b| {
            if (b.global == core_global) {
                if (fn_obj.variant != .aot_export or fn_owner != b.instance) return false;
            }
        }
        return true;
    }

    /// Intern a C `wasm_ref_t*` into the store's externref table, returning a
    /// non-zero 1-based handle (`null` when `ref == null`). Retains `ref`.
    pub fn internExternRef(self: *StoreObj, ref: ?*c.WasmRef) !?u32 {
        const r = ref orelse return null;
        self.state_mutex.lock();
        defer self.state_mutex.unlock();
        for (self.externrefs.items, 0..) |existing, i| {
            if (existing != null and refs.refSame(existing, r)) {
                return @intCast(i + 1);
            }
        }
        const dup: *c.WasmRef = @ptrCast(refs.refCopy(r).?);
        self.externrefs.append(alloc(), dup) catch |err| {
            refs.refDelete(dup);
            return err;
        };
        return @intCast(self.externrefs.items.len);
    }

    /// Look up an interned `externref` handle, returning a newly retained
    /// `wasm_ref_t*` (or `null` if handle is null or out of range).
    pub fn lookupExternRefCopy(self: *StoreObj, handle: ?u32) ?*c.WasmRef {
        const h = handle orelse return null;
        self.state_mutex.lock();
        defer self.state_mutex.unlock();
        if (h == 0 or h > self.externrefs.items.len) return null;
        const stored = self.externrefs.items[h - 1] orelse return null;
        return @ptrCast(refs.refCopy(stored));
    }

    pub fn ensureTrampolinePool(self: *StoreObj) ?*host_trampolines.TrampolinePool {
        if (comptime !config.aot) return null;
        self.pool_mutex.lock();
        defer self.pool_mutex.unlock();
        if (self.trampoline_pool) |p| return p;
        const pool = alloc().create(host_trampolines.TrampolinePool) catch return null;
        pool.* = host_trampolines.TrampolinePool.init(alloc()) catch {
            alloc().destroy(pool);
            return null;
        };
        self.trampoline_pool = pool;
        return pool;
    }

    /// Allocate a store-lived direct-callback trampoline slot targeting
    /// `fn_obj` (cached per `(fn_obj, wide)` so bulk `wasm_table_grow` or
    /// repeated `wasm_table_set` reuses one immutable stub) and retain
    /// `fn_obj` until `StoreObj.destroy()`.
    pub fn allocStoreDirectCallback(
        self: *StoreObj,
        fn_obj: *func_mod.FuncObj,
        lowered_sig: host_trampolines.LoweredSig,
        direct_fn: host_trampolines.DirectCallback,
        wide_fn: host_trampolines.DirectCallbackWide,
        import_module: []const u8,
        import_field: []const u8,
    ) error{ OutOfMemory, OutOfTrampolineSlots, SignatureTooWide, PoolUnavailable }!*const anyopaque {
        if (comptime !config.aot) return error.PoolUnavailable;
        const effective_args = lowered_sig.param_types.len + @intFromBool(lowered_sig.has_retptr);
        if (effective_args > 15 or lowered_sig.result_types.len > 16) return error.SignatureTooWide;
        const key = DirectStubKey{ .func = fn_obj, .wide = effective_args > 9 };

        // Fast path: return cached immutable stub under `state_mutex`.
        {
            self.state_mutex.lock();
            defer self.state_mutex.unlock();
            if (self.direct_stub_cache.get(key)) |cached| return cached;
        }

        // Slow path: serialize allocation under `pool_mutex` -> `state_mutex`
        // (consistent lock order) and double-check cache before reserving a slot.
        self.pool_mutex.lock();
        defer self.pool_mutex.unlock();

        const pool = self.trampoline_pool orelse blk: {
            const p = alloc().create(host_trampolines.TrampolinePool) catch return error.OutOfMemory;
            p.* = host_trampolines.TrampolinePool.init(alloc()) catch {
                alloc().destroy(p);
                return error.PoolUnavailable;
            };
            self.trampoline_pool = p;
            break :blk p;
        };

        {
            self.state_mutex.lock();
            defer self.state_mutex.unlock();
            if (self.direct_stub_cache.get(key)) |cached| return cached;
            fn_obj.header.retain();
            self.retained_trampoline_funcs.append(alloc(), fn_obj) catch {
                fn_obj.header.release();
                return error.OutOfMemory;
            };
        }

        pool.setNextImportContext(import_module, import_field);
        const ds = pool.allocDirectCallbackSlot(fn_obj, lowered_sig, direct_fn, wide_fn) catch |err| {
            return err;
        };
        const stub: *const anyopaque = @ptrCast(ds.stub);
        {
            self.state_mutex.lock();
            defer self.state_mutex.unlock();
            self.direct_stub_cache.put(alloc(), key, stub) catch {};
        }
        return stub;
    }
};

// ---------------------------------------------------------------------------
// Exported C API: Config, Engine, Store
// ---------------------------------------------------------------------------

pub export fn wasm_config_new() callconv(.c) ?*c.WasmConfig {
    return @ptrCast(ConfigObj.create() orelse return null);
}

pub export fn wasm_config_delete(cfg: ?*c.WasmConfig) callconv(.c) void {
    const obj = ConfigObj.fromC(cfg) orelse return;
    obj.destroy();
}

pub export fn wasm_engine_new() callconv(.c) ?*c.WasmEngine {
    return @ptrCast(EngineObj.create(.{}) orelse return null);
}

pub export fn wasm_engine_new_with_config(cfg: ?*c.WasmConfig) callconv(.c) ?*c.WasmEngine {
    const data: ConfigData = if (ConfigObj.fromC(cfg)) |cfg_obj| blk: {
        const d = cfg_obj.data;
        cfg_obj.destroy();
        break :blk d;
    } else .{};
    return @ptrCast(EngineObj.create(data) orelse return null);
}

pub export fn wasm_engine_delete(eng: ?*c.WasmEngine) callconv(.c) void {
    const obj = EngineObj.fromC(eng) orelse return;
    obj.release();
}

pub export fn wasm_store_new(eng: ?*c.WasmEngine) callconv(.c) ?*c.WasmStore {
    const eng_obj = EngineObj.fromC(eng) orelse return null;
    return @ptrCast(StoreObj.create(eng_obj) orelse return null);
}

pub export fn wasm_store_delete(store: ?*c.WasmStore) callconv(.c) void {
    const obj = StoreObj.fromC(store) orelse return;
    obj.destroy();
}
