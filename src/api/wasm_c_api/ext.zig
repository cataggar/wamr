//! WAMR extensions to the standard WebAssembly C API (`include/wamr_ext.h`).

const c = @import("c_types.zig");
const refs = @import("refs.zig");
const engine = @import("engine.zig");
const module_mod = @import("module.zig");
const instance_mod = @import("instance.zig");
const wasi_api = @import("wasi.zig");

pub export fn wamr_config_set_backend(cfg_ptr: ?*c.WasmConfig, backend: u32) callconv(.c) void {
    const cfg = engine.ConfigObj.fromC(cfg_ptr) orelse return;
    cfg.data.backend = c.WamrBackend.fromU32(backend) orelse .auto;
}

pub export fn wamr_config_set_fuel(cfg_ptr: ?*c.WasmConfig, fuel: u64) callconv(.c) void {
    const cfg = engine.ConfigObj.fromC(cfg_ptr) orelse return;
    cfg.data.fuel = fuel;
}

pub export fn wamr_config_set_max_memory_pages(cfg_ptr: ?*c.WasmConfig, max_pages: u32) callconv(.c) void {
    const cfg = engine.ConfigObj.fromC(cfg_ptr) orelse return;
    cfg.data.max_memory_pages = max_pages;
}

pub export fn wamr_config_set_max_table_elements(cfg_ptr: ?*c.WasmConfig, max_elements: u32) callconv(.c) void {
    const cfg = engine.ConfigObj.fromC(cfg_ptr) orelse return;
    cfg.data.max_table_elements = max_elements;
}

pub export fn wamr_module_new_precompiled(
    store_ptr: ?*c.WasmStore,
    binary: ?*const c.WasmByteVec,
) callconv(.c) ?*c.WasmModule {
    const store = engine.StoreObj.fromC(store_ptr) orelse return null;
    const vec = binary orelse return null;
    const obj = module_mod.ModuleObj.loadPrecompiledForStore(store, vec.slice()) orelse return null;
    return obj.asC();
}

pub export fn wamr_module_backend(mod_ptr: ?*const c.WasmModule) callconv(.c) u32 {
    const mod = module_mod.ModuleObj.fromCConst(mod_ptr) orelse return @backingInt(c.WamrBackend.auto);
    return @backingInt(mod.backend);
}

pub export fn wamr_store_set_wasi(store_ptr: ?*c.WasmStore, cfg_ptr: ?*c.WasiConfig) callconv(.c) void {
    const store = engine.StoreObj.fromC(store_ptr) orelse {
        if (wasi_api.WasiConfigObj.fromC(cfg_ptr)) |wc| wc.destroy();
        return;
    };
    store.setWasiConfig(wasi_api.WasiConfigObj.fromC(cfg_ptr));
}

pub export fn wamr_store_wasi_exit_code(store_ptr: ?*const c.WasmStore, out: ?*u32) callconv(.c) bool {
    const store = engine.StoreObj.fromCConst(store_ptr) orelse return false;
    const code = store.last_wasi_exit_code orelse return false;
    if (out) |dst| dst.* = code;
    return true;
}

pub export fn wamr_instance_new_wasi(
    store_ptr: ?*c.WasmStore,
    mod_ptr: ?*const c.WasmModule,
    cfg_ptr: ?*c.WasiConfig,
    extra_imports: ?*const c.WasmExternVec,
    trap_out: ?*?*c.WasmTrap,
) callconv(.c) ?*c.WasmInstance {
    if (trap_out) |t| t.* = null;
    // Always consume ownership of `config`.
    const cfg_obj = wasi_api.WasiConfigObj.fromC(cfg_ptr);
    defer if (cfg_obj) |co| co.destroy();

    const store = engine.StoreObj.fromC(store_ptr) orelse {
        if (trap_out) |t| t.* = if (refs.TrapObj.create("null store")) |tr| tr.asC() else null;
        return null;
    };
    const mod: *module_mod.ModuleObj = @constCast(module_mod.ModuleObj.fromCConst(mod_ptr) orelse {
        if (trap_out) |t| t.* = if (refs.TrapObj.create("null module")) |tr| tr.asC() else null;
        return null;
    });
    const inst = instance_mod.instantiateModule(store, mod, cfg_obj, extra_imports, trap_out) orelse return null;
    return inst.asC();
}
