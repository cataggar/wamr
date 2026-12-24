//! Module compilation, validation, introspection, serialization, and sharing
//! for `wasm.h` (`wasm_module_*`, `wasm_shared_module_*`).
//!
//! Supports all three WAMR backends transparently:
//! - Interpreter (`.wasm` when `config.interp`)
//! - Precompiled AOT (`.cwasm` when `config.aot`)
//! - In-process JIT (`.wasm` compiled to `.cwasm` when `config.jit`)

const std = @import("std");
const config = @import("../../config.zig");
const core_types = @import("../../runtime/common/types.zig");
const interp_loader = @import("../../runtime/interpreter/loader.zig");
const aot_loader = @import("../../runtime/aot/loader.zig");
const aot_compile = @import("../../component/aot_compile.zig");
const parallel = @import("../../compiler/parallel.zig");
const c = @import("c_types.zig");
const ty = @import("types.zig");
const engine = @import("engine.zig");

const alloc = c.allocator;

// ---------------------------------------------------------------------------
// Binary format detection
// ---------------------------------------------------------------------------

pub fn isAotBinary(bytes: []const u8) bool {
    if (bytes.len < 4) return false;
    return std.mem.readInt(u32, bytes[0..4], .little) == core_types.aot_magic;
}

pub fn isWasmBinary(bytes: []const u8) bool {
    if (bytes.len < 8) return false;
    const magic = std.mem.readInt(u32, bytes[0..4], .little);
    const ver = std.mem.readInt(u32, bytes[4..8], .little);
    return magic == core_types.wasm_magic and ver == core_types.wasm_version;
}

/// Check whether a module's concrete backend is permitted by `store`'s engine
/// policy (backend selector and fuel metering). Enforced on `wasm_module_obtain`
/// and `wasm_instance_new` / `wamr_instance_new_wasi`.
pub fn isBackendAllowedForStore(store: *const engine.StoreObj, mod_backend: c.WamrBackend) bool {
    const cfg = store.engine.cfg;
    if (cfg.fuel > 0 and mod_backend != .interp) return false;
    return switch (cfg.backend) {
        .auto => true,
        .interp => mod_backend == .interp,
        .aot => mod_backend == .aot,
        .jit => mod_backend == .jit or mod_backend == .aot,
    };
}

fn skipLeb(code: []const u8, ip: *usize) void {
    while (ip.* < code.len) {
        const byte = code[ip.*];
        ip.* += 1;
        if ((byte & 0x80) == 0) break;
    }
}

fn readLebU32(code: []const u8, ip: *usize) u32 {
    var result: u32 = 0;
    var shift: u5 = 0;
    while (ip.* < code.len) {
        const byte = code[ip.*];
        ip.* += 1;
        result |= @as(u32, byte & 0x7f) << shift;
        if ((byte & 0x80) == 0 or shift >= 28) break;
        shift += 7;
    }
    return result;
}

fn skipBlockType(code: []const u8, ip: *usize) void {
    if (ip.* >= code.len) return;
    if (code[ip.*] == 0x63 or code[ip.*] == 0x64) {
        ip.* += 1;
    }
    skipLeb(code, ip);
}

fn skipMemArg(code: []const u8, ip: *usize) void {
    const flags = readLebU32(code, ip);
    if ((flags & 0x40) != 0) _ = readLebU32(code, ip);
    skipLeb(code, ip);
}

fn codeUsesTypedRefCall(code: []const u8) bool {
    var ip: usize = 0;
    while (ip < code.len) {
        const op = code[ip];
        ip += 1;
        switch (op) {
            0x14, 0x15, 0xfb => return true,
            0x02, 0x03, 0x04 => skipBlockType(code, &ip),
            0x08, 0x0c, 0x0d, 0x10, 0x12, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x3f, 0x40, 0xd2, 0xd5, 0xd6 => skipLeb(code, &ip),
            0x0e => {
                const count = readLebU32(code, &ip);
                var i: u32 = 0;
                while (i <= count and ip < code.len) : (i += 1) skipLeb(code, &ip);
            },
            0x11, 0x13 => {
                skipLeb(code, &ip);
                skipLeb(code, &ip);
            },
            0x1c => {
                const count = readLebU32(code, &ip);
                var i: u32 = 0;
                while (i < count and ip < code.len) : (i += 1) skipBlockType(code, &ip);
            },
            0x1f => {
                skipBlockType(code, &ip);
                const count = readLebU32(code, &ip);
                var i: u32 = 0;
                while (i < count and ip < code.len) : (i += 1) {
                    const catch_kind = readLebU32(code, &ip);
                    if (catch_kind == 0 or catch_kind == 1) skipLeb(code, &ip);
                    skipLeb(code, &ip);
                }
            },
            0x28...0x3e => skipMemArg(code, &ip),
            0x41, 0x42, 0xd0 => skipLeb(code, &ip),
            0x43 => ip = @min(code.len, ip + 4),
            0x44 => ip = @min(code.len, ip + 8),
            0xfc => {
                const sub = readLebU32(code, &ip);
                switch (sub) {
                    0...7 => {},
                    8, 10, 12, 14 => {
                        skipLeb(code, &ip);
                        skipLeb(code, &ip);
                    },
                    9, 11, 13, 15, 16, 17 => skipLeb(code, &ip),
                    else => return true,
                }
            },
            0xfd => {
                const sub = readLebU32(code, &ip);
                switch (sub) {
                    0...11, 92, 93 => skipMemArg(code, &ip),
                    12, 13 => ip = @min(code.len, ip + 16),
                    21...34 => ip = @min(code.len, ip + 1),
                    84...91 => {
                        skipMemArg(code, &ip);
                        ip = @min(code.len, ip + 1);
                    },
                    else => {},
                }
            },
            0xfe => {
                const sub = readLebU32(code, &ip);
                if (sub == 3) {
                    ip = @min(code.len, ip + 1);
                } else {
                    skipMemArg(code, &ip);
                }
            },
            else => {},
        }
    }
    return false;
}

fn requiresInterpreterTypedRefs(wasm_mod: *const core_types.WasmModule) bool {
    for (wasm_mod.types) |func_type| {
        for (func_type.param_tidxs) |type_idx| {
            if (type_idx != 0xffff_ffff) return true;
        }
        for (func_type.result_tidxs) |type_idx| {
            if (type_idx != 0xffff_ffff) return true;
        }
    }
    for (wasm_mod.imports) |import_desc| {
        if (import_desc.kind == .table) {
            if (import_desc.table_type) |table_type| {
                if (table_type.elem_tidx != 0xffff_ffff) return true;
            }
        } else if (import_desc.kind == .global) {
            if (import_desc.global_type) |global_type| {
                if (global_type.type_idx != 0xffff_ffff) return true;
            }
        }
    }
    for (wasm_mod.tables) |table_type| {
        if (table_type.elem_tidx != 0xffff_ffff) return true;
    }
    for (wasm_mod.globals) |global| {
        if (global.global_type.type_idx != 0xffff_ffff) return true;
    }
    for (wasm_mod.functions) |function| {
        if (codeUsesTypedRefCall(function.code)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// ModuleObj & SharedModuleObj
// ---------------------------------------------------------------------------

pub const ModuleObj = struct {
    header: c.RefHeader,
    backend: c.WamrBackend,
    /// Owned copy of original input bytes (`.wasm` or `.cwasm`).
    raw_bytes: []u8,
    /// Owned `.cwasm` bytes produced by in-process JIT compilation (empty for
    /// `.interp` and `.aot`).
    compiled_cwasm: []u8 = &.{},

    interp_arena: if (config.interp) ?std.heap.ArenaAllocator else void =
        if (config.interp) null else {},
    interp_module: if (config.interp) ?core_types.WasmModule else void =
        if (config.interp) null else {},

    aot_arena: if (config.aot) ?std.heap.ArenaAllocator else void =
        if (config.aot) null else {},
    aot_module: if (config.aot) ?aot_loader.AotModule else void =
        if (config.aot) null else {},

    fn destroyHdr(hdr: *c.RefHeader) void {
        const self: *ModuleObj = @fieldParentPtr("header", hdr);
        if (comptime config.interp) {
            if (self.interp_arena) |*arena| arena.deinit();
        }
        if (comptime config.aot) {
            if (self.aot_arena) |*arena| arena.deinit();
        }
        if (self.compiled_cwasm.len > 0) alloc().free(self.compiled_cwasm);
        if (self.raw_bytes.len > 0) alloc().free(self.raw_bytes);
        alloc().destroy(self);
    }

    pub fn fromC(ptr: ?*c.WasmModule) ?*ModuleObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromCConst(ptr: ?*const c.WasmModule) ?*const ModuleObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn asC(self: *ModuleObj) *c.WasmModule {
        return @ptrCast(self);
    }

    pub fn loadPrecompiled(bytes: []const u8) ?*ModuleObj {
        if (comptime !config.aot) return null;
        if (!isAotBinary(bytes)) return null;

        const owned = alloc().dupe(u8, bytes) catch return null;
        var aot_arena = std.heap.ArenaAllocator.init(alloc());
        const aot_mod = aot_loader.load(owned, aot_arena.allocator()) catch {
            aot_arena.deinit();
            alloc().free(owned);
            return null;
        };

        const obj = alloc().create(ModuleObj) catch {
            aot_arena.deinit();
            alloc().free(owned);
            return null;
        };
        obj.* = .{
            .header = c.RefHeader.init(.module, destroyHdr, null),
            .backend = .aot,
            .raw_bytes = owned,
            .aot_arena = aot_arena,
            .aot_module = aot_mod,
        };
        return obj;
    }

    pub fn loadInterp(bytes: []const u8) ?*ModuleObj {
        if (comptime !config.interp) return null;
        if (!isWasmBinary(bytes)) return null;

        const owned = alloc().dupe(u8, bytes) catch return null;
        var interp_arena = std.heap.ArenaAllocator.init(alloc());
        const wasm_mod = interp_loader.load(owned, interp_arena.allocator()) catch {
            interp_arena.deinit();
            alloc().free(owned);
            return null;
        };

        const obj = alloc().create(ModuleObj) catch {
            interp_arena.deinit();
            alloc().free(owned);
            return null;
        };
        obj.* = .{
            .header = c.RefHeader.init(.module, destroyHdr, null),
            .backend = .interp,
            .raw_bytes = owned,
            .interp_arena = interp_arena,
            .interp_module = wasm_mod,
        };
        return obj;
    }

    pub fn loadJit(bytes: []const u8) ?*ModuleObj {
        if (comptime !config.jit) return null;
        if (!isWasmBinary(bytes)) return null;

        var scratch = std.heap.ArenaAllocator.init(alloc());
        defer scratch.deinit();
        const parsed = interp_loader.load(bytes, scratch.allocator()) catch return null;
        if (requiresInterpreterTypedRefs(&parsed)) return null;

        const owned = alloc().dupe(u8, bytes) catch return null;
        const cwasm = aot_compile.compileCoreWasm(alloc(), owned, .{ .jobs = parallel.defaultJobs() }) catch {
            alloc().free(owned);
            return null;
        };

        var aot_arena = std.heap.ArenaAllocator.init(alloc());
        const aot_mod = aot_loader.load(cwasm, aot_arena.allocator()) catch {
            aot_arena.deinit();
            alloc().free(cwasm);
            alloc().free(owned);
            return null;
        };

        const obj = alloc().create(ModuleObj) catch {
            aot_arena.deinit();
            alloc().free(cwasm);
            alloc().free(owned);
            return null;
        };
        obj.* = .{
            .header = c.RefHeader.init(.module, destroyHdr, null),
            .backend = .jit,
            .raw_bytes = owned,
            .compiled_cwasm = cwasm,
            .aot_arena = aot_arena,
            .aot_module = aot_mod,
        };
        return obj;
    }

    /// Load a standard `.wasm` bytecode module (`\0asm`) according to the
    /// store's backend preference, fuel configuration, and build flags.
    /// Never accepts precompiled `.cwasm` native code (use `loadPrecompiledForStore`
    /// or `wasm_module_deserialize` for trusted precompiled artifacts).
    pub fn loadWasmForStore(store: *const engine.StoreObj, bytes: []const u8) ?*ModuleObj {
        if (!isWasmBinary(bytes)) return null;
        const pref = store.engine.cfg.backend;
        if (store.engine.cfg.fuel > 0) {
            return switch (pref) {
                .aot, .jit => null,
                .interp, .auto => loadInterp(bytes),
            };
        }

        switch (pref) {
            .aot => return null,
            .interp => return loadInterp(bytes),
            .jit => return loadJit(bytes),
            .auto => {
                if (comptime config.jit) {
                    if (loadJit(bytes)) |m| return m;
                }
                if (comptime config.interp) {
                    return loadInterp(bytes);
                }
                return null;
            },
        }
    }

    /// Load a trusted precompiled `.cwasm` artifact (`\0aot`) if allowed by
    /// the store's backend and fuel configuration.
    pub fn loadPrecompiledForStore(store: *const engine.StoreObj, bytes: []const u8) ?*ModuleObj {
        if (comptime !config.aot) return null;
        if (!isAotBinary(bytes)) return null;
        if (store.engine.cfg.backend == .interp) return null;
        if (store.engine.cfg.fuel > 0) return null;
        return loadPrecompiled(bytes);
    }
};

pub const SharedModuleObj = struct {
    module: *ModuleObj,

    pub fn create(mod: *ModuleObj) ?*SharedModuleObj {
        const obj = alloc().create(SharedModuleObj) catch return null;
        mod.header.retain();
        obj.* = .{ .module = mod };
        return obj;
    }

    pub fn destroy(self: *SharedModuleObj) void {
        self.module.header.release();
        alloc().destroy(self);
    }

    pub fn fromC(ptr: ?*c.WasmSharedModule) ?*SharedModuleObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromCConst(ptr: ?*const c.WasmSharedModule) ?*const SharedModuleObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }
};

// ---------------------------------------------------------------------------
// Import / Export type builders (Interpreter and AOT)
// ---------------------------------------------------------------------------

fn buildInterpImportExternType(mod: *const core_types.WasmModule, imp: core_types.ImportDesc) ?*ty.ExternTypeObj {
    return switch (imp.kind) {
        .function => blk: {
            const tidx = imp.func_type_idx orelse return null;
            if (tidx >= mod.types.len) return null;
            const ft = mod.types[tidx];
            break :blk ty.ExternTypeObj.createFuncFromSlices(ft.params, ft.results);
        },
        .global => blk: {
            const gt = imp.global_type orelse return null;
            break :blk ty.ExternTypeObj.createGlobalFromCore(gt);
        },
        .table => blk: {
            const tt = imp.table_type orelse return null;
            break :blk ty.ExternTypeObj.createTableFromCore(tt);
        },
        .memory => blk: {
            const mt = imp.memory_type orelse return null;
            break :blk ty.ExternTypeObj.createMemoryFromCore(mt);
        },
        .tag => blk: {
            const tidx = imp.tag_type_idx orelse return null;
            if (tidx >= mod.types.len) return null;
            const ft = mod.types[tidx];
            const ft_obj = ty.ExternTypeObj.createFuncFromSlices(ft.params, ft.results) orelse return null;
            break :blk ty.ExternTypeObj.createTag(ft_obj) orelse {
                ft_obj.destroy();
                return null;
            };
        },
    };
}

fn buildInterpExportExternType(mod: *const core_types.WasmModule, exp: core_types.ExportDesc) ?*ty.ExternTypeObj {
    return switch (exp.kind) {
        .function => blk: {
            const ft = mod.getFuncType(exp.index) orelse return null;
            break :blk ty.ExternTypeObj.createFuncFromSlices(ft.params, ft.results);
        },
        .global => blk: {
            if (exp.index < mod.import_global_count) {
                var idx: u32 = 0;
                for (mod.imports) |imp| {
                    if (imp.kind == .global) {
                        if (idx == exp.index) {
                            const gt = imp.global_type orelse return null;
                            break :blk ty.ExternTypeObj.createGlobalFromCore(gt);
                        }
                        idx += 1;
                    }
                }
                return null;
            }
            const local_idx = exp.index - mod.import_global_count;
            if (local_idx >= mod.globals.len) return null;
            break :blk ty.ExternTypeObj.createGlobalFromCore(mod.globals[local_idx].global_type);
        },
        .table => blk: {
            if (exp.index < mod.import_table_count) {
                var idx: u32 = 0;
                for (mod.imports) |imp| {
                    if (imp.kind == .table) {
                        if (idx == exp.index) {
                            const tt = imp.table_type orelse return null;
                            break :blk ty.ExternTypeObj.createTableFromCore(tt);
                        }
                        idx += 1;
                    }
                }
                return null;
            }
            const local_idx = exp.index - mod.import_table_count;
            if (local_idx >= mod.tables.len) return null;
            break :blk ty.ExternTypeObj.createTableFromCore(mod.tables[local_idx]);
        },
        .memory => blk: {
            if (exp.index < mod.import_memory_count) {
                var idx: u32 = 0;
                for (mod.imports) |imp| {
                    if (imp.kind == .memory) {
                        if (idx == exp.index) {
                            const mt = imp.memory_type orelse return null;
                            break :blk ty.ExternTypeObj.createMemoryFromCore(mt);
                        }
                        idx += 1;
                    }
                }
                return null;
            }
            const local_idx = exp.index - mod.import_memory_count;
            if (local_idx >= mod.memories.len) return null;
            break :blk ty.ExternTypeObj.createMemoryFromCore(mod.memories[local_idx]);
        },
        .tag => blk: {
            const tidx: u32 = if (exp.index < mod.import_tag_count) find_imp: {
                var idx: u32 = 0;
                for (mod.imports) |imp| {
                    if (imp.kind == .tag) {
                        if (idx == exp.index) break :find_imp imp.tag_type_idx orelse return null;
                        idx += 1;
                    }
                }
                return null;
            } else local_tag: {
                const li = exp.index - mod.import_tag_count;
                if (li >= mod.tag_types.len) return null;
                break :local_tag mod.tag_types[li];
            };
            if (tidx >= mod.types.len) return null;
            const ft = mod.types[tidx];
            const ft_obj = ty.ExternTypeObj.createFuncFromSlices(ft.params, ft.results) orelse return null;
            break :blk ty.ExternTypeObj.createTag(ft_obj) orelse {
                ft_obj.destroy();
                return null;
            };
        },
    };
}

pub fn aotGetFuncType(mod: *const aot_loader.AotModule, func_idx: u32) ?aot_loader.AotFuncType {
    if (func_idx < mod.import_function_count) {
        var idx: u32 = 0;
        for (mod.imports) |imp| {
            if (imp.kind == .function) {
                if (idx == func_idx) {
                    if (imp.func_type_idx >= mod.func_types.len) return null;
                    return mod.func_types[imp.func_type_idx];
                }
                idx += 1;
            }
        }
        return null;
    }
    const local_idx = func_idx - mod.import_function_count;
    if (local_idx >= mod.local_func_type_indices.len) return null;
    const tidx = mod.local_func_type_indices[local_idx];
    if (tidx >= mod.func_types.len) return null;
    return mod.func_types[tidx];
}

fn buildAotExportExternType(mod: *const aot_loader.AotModule, exp: core_types.ExportDesc) ?*ty.ExternTypeObj {
    return switch (exp.kind) {
        .function => blk: {
            const ft = aotGetFuncType(mod, exp.index) orelse return null;
            break :blk ty.ExternTypeObj.createFuncFromSlices(ft.params, ft.results);
        },
        .global => blk: {
            if (exp.index < mod.imported_globals.len) {
                const ig = mod.imported_globals[exp.index];
                break :blk ty.ExternTypeObj.createGlobalFromCore(.{
                    .val_type = ig.val_type,
                    .mutability = if (ig.mutable) .mutable else .immutable,
                });
            }
            const li = exp.index - @as(u32, @intCast(mod.imported_globals.len));
            if (li >= mod.global_inits.len) return null;
            const gi = mod.global_inits[li];
            const vt: core_types.ValType = @fromBackingInt(@intCast(gi.val_type));
            break :blk ty.ExternTypeObj.createGlobalFromCore(.{
                .val_type = vt,
                .mutability = if (gi.mutability != 0) .mutable else .immutable,
            });
        },
        .table => blk: {
            if (exp.index < mod.imported_tables.len) {
                const it = mod.imported_tables[exp.index];
                break :blk ty.ExternTypeObj.createTableFromCore(.{
                    .elem_type = it.elem_type,
                    .limits = .{ .min = it.min, .max = if (it.max) |m| m else null },
                });
            }
            const li = exp.index - @as(u32, @intCast(mod.imported_tables.len));
            if (li >= mod.tables.len) return null;
            break :blk ty.ExternTypeObj.createTableFromCore(mod.tables[li]);
        },
        .memory => blk: {
            if (exp.index < mod.imported_memories.len) {
                const im = mod.imported_memories[exp.index];
                break :blk ty.ExternTypeObj.createMemory(.{
                    .min = im.min,
                    .max = im.max orelse c.wasm_limits_max_default,
                });
            }
            const li = exp.index - @as(u32, @intCast(mod.imported_memories.len));
            if (li >= mod.memories.len) return null;
            break :blk ty.ExternTypeObj.createMemoryFromCore(mod.memories[li]);
        },
        .tag => blk: {
            const tidx: u32 = if (exp.index < mod.imported_tags.len)
                mod.imported_tags[exp.index].type_idx
            else local_tag: {
                const li = exp.index - @as(u32, @intCast(mod.imported_tags.len));
                if (li >= mod.tag_types.len) return null;
                break :local_tag mod.tag_types[li];
            };
            if (tidx >= mod.func_types.len) return null;
            const ft = mod.func_types[tidx];
            const ft_obj = ty.ExternTypeObj.createFuncFromSlices(ft.params, ft.results) orelse return null;
            break :blk ty.ExternTypeObj.createTag(ft_obj) orelse {
                ft_obj.destroy();
                return null;
            };
        },
    };
}

// ---------------------------------------------------------------------------
// Exported C API: wasm_module_* and wasm_shared_module_*
// ---------------------------------------------------------------------------

pub export fn wasm_module_new(
    store_ptr: ?*c.WasmStore,
    binary: ?*const c.WasmByteVec,
) callconv(.c) ?*c.WasmModule {
    const store = engine.StoreObj.fromC(store_ptr) orelse return null;
    const vec = binary orelse return null;
    const bytes = vec.slice();
    const obj = ModuleObj.loadWasmForStore(store, bytes) orelse return null;
    return obj.asC();
}

pub export fn wasm_module_validate(
    store_ptr: ?*c.WasmStore,
    binary: ?*const c.WasmByteVec,
) callconv(.c) bool {
    const store = engine.StoreObj.fromC(store_ptr) orelse return false;
    const vec = binary orelse return false;
    const bytes = vec.slice();
    if (bytes.len < 8) return false;

    // Standard `wasm_module_validate` accepts only `.wasm` bytecode (`\0asm`),
    // rejecting precompiled `.cwasm` native code artifacts.
    if (!isWasmBinary(bytes)) return false;
    if (store.engine.cfg.backend == .aot) return false;
    if (store.engine.cfg.fuel > 0 and store.engine.cfg.backend == .jit) return false;

    if (comptime config.interp) {
        var scratch = std.heap.ArenaAllocator.init(alloc());
        defer scratch.deinit();
        _ = interp_loader.load(bytes, scratch.allocator()) catch return false;
        return true;
    }

    if (comptime config.jit) {
        const cwasm = aot_compile.compileCoreWasm(alloc(), bytes, .{ .jobs = parallel.defaultJobs() }) catch return false;
        alloc().free(cwasm);
        return true;
    }
    return false;
}

pub export fn wasm_module_imports(
    mod_ptr: ?*const c.WasmModule,
    out: ?*c.WasmImporttypeVec,
) callconv(.c) void {
    const dst = out orelse return;
    dst.* = .{};
    const mod = ModuleObj.fromCConst(mod_ptr) orelse return;

    if (comptime config.interp) {
        if (mod.interp_module) |*im| {
            if (im.imports.len == 0) return;
            const buf = alloc().alloc(?*c.WasmImporttype, im.imports.len) catch return;
            var count: usize = 0;
            errdefer {
                for (buf[0..count]) |it| ty.wasm_importtype_delete(it);
                alloc().free(buf);
            }
            for (im.imports) |imp| {
                const et = buildInterpImportExternType(im, imp) orelse {
                    for (buf[0..count]) |it| ty.wasm_importtype_delete(it);
                    alloc().free(buf);
                    return;
                };
                const obj = ty.ImportTypeObj.createFromSlices(imp.module_name, imp.field_name, et) orelse {
                    et.destroy();
                    for (buf[0..count]) |it| ty.wasm_importtype_delete(it);
                    alloc().free(buf);
                    return;
                };
                buf[count] = @ptrCast(obj);
                count += 1;
            }
            dst.* = .{ .size = count, .data = buf.ptr };
            return;
        }
    }

    if (comptime config.aot) {
        if (mod.aot_module) |*am| {
            if (am.imports.len == 0) return;
            const buf = alloc().alloc(?*c.WasmImporttype, am.imports.len) catch return;
            var count: usize = 0;
            var t_idx: usize = 0;
            var m_idx: usize = 0;
            var g_idx: usize = 0;
            var tag_idx: usize = 0;
            for (am.imports) |imp| {
                const et_opt: ?*ty.ExternTypeObj = switch (imp.kind) {
                    .function => if (imp.func_type_idx < am.func_types.len)
                        ty.ExternTypeObj.createFuncFromSlices(
                            am.func_types[imp.func_type_idx].params,
                            am.func_types[imp.func_type_idx].results,
                        )
                    else
                        null,
                    .table => blk: {
                        if (t_idx >= am.imported_tables.len) break :blk null;
                        const it = am.imported_tables[t_idx];
                        t_idx += 1;
                        break :blk ty.ExternTypeObj.createTableFromCore(.{
                            .elem_type = it.elem_type,
                            .limits = .{ .min = it.min, .max = if (it.max) |m| m else null },
                        });
                    },
                    .memory => blk: {
                        if (m_idx >= am.imported_memories.len) break :blk null;
                        const im = am.imported_memories[m_idx];
                        m_idx += 1;
                        break :blk ty.ExternTypeObj.createMemory(.{
                            .min = im.min,
                            .max = im.max orelse c.wasm_limits_max_default,
                        });
                    },
                    .global => blk: {
                        if (g_idx >= am.imported_globals.len) break :blk null;
                        const ig = am.imported_globals[g_idx];
                        g_idx += 1;
                        break :blk ty.ExternTypeObj.createGlobalFromCore(.{
                            .val_type = ig.val_type,
                            .mutability = if (ig.mutable) .mutable else .immutable,
                        });
                    },
                    .tag => blk: {
                        if (tag_idx >= am.imported_tags.len) break :blk null;
                        const itag = am.imported_tags[tag_idx];
                        tag_idx += 1;
                        if (itag.type_idx >= am.func_types.len) break :blk null;
                        const ft = am.func_types[itag.type_idx];
                        const ft_obj = ty.ExternTypeObj.createFuncFromSlices(ft.params, ft.results) orelse break :blk null;
                        break :blk ty.ExternTypeObj.createTag(ft_obj) orelse {
                            ft_obj.destroy();
                            break :blk null;
                        };
                    },
                };
                const et = et_opt orelse {
                    for (buf[0..count]) |it| ty.wasm_importtype_delete(it);
                    alloc().free(buf);
                    return;
                };
                const obj = ty.ImportTypeObj.createFromSlices(imp.module_name, imp.field_name, et) orelse {
                    et.destroy();
                    for (buf[0..count]) |it| ty.wasm_importtype_delete(it);
                    alloc().free(buf);
                    return;
                };
                buf[count] = @ptrCast(obj);
                count += 1;
            }
            dst.* = .{ .size = count, .data = buf.ptr };
        }
    }
}

pub export fn wasm_module_exports(
    mod_ptr: ?*const c.WasmModule,
    out: ?*c.WasmExporttypeVec,
) callconv(.c) void {
    const dst = out orelse return;
    dst.* = .{};
    const mod = ModuleObj.fromCConst(mod_ptr) orelse return;

    if (comptime config.interp) {
        if (mod.interp_module) |*im| {
            if (im.exports.len == 0) return;
            const buf = alloc().alloc(?*c.WasmExporttype, im.exports.len) catch return;
            var count: usize = 0;
            for (im.exports) |exp| {
                const et = buildInterpExportExternType(im, exp) orelse {
                    for (buf[0..count]) |xt| ty.wasm_exporttype_delete(xt);
                    alloc().free(buf);
                    return;
                };
                const obj = ty.ExportTypeObj.createFromSlice(exp.name, et) orelse {
                    et.destroy();
                    for (buf[0..count]) |xt| ty.wasm_exporttype_delete(xt);
                    alloc().free(buf);
                    return;
                };
                buf[count] = @ptrCast(obj);
                count += 1;
            }
            dst.* = .{ .size = count, .data = buf.ptr };
            return;
        }
    }

    if (comptime config.aot) {
        if (mod.aot_module) |*am| {
            if (am.exports.len == 0) return;
            const buf = alloc().alloc(?*c.WasmExporttype, am.exports.len) catch return;
            var count: usize = 0;
            for (am.exports) |exp| {
                const et = buildAotExportExternType(am, exp) orelse {
                    for (buf[0..count]) |xt| ty.wasm_exporttype_delete(xt);
                    alloc().free(buf);
                    return;
                };
                const obj = ty.ExportTypeObj.createFromSlice(exp.name, et) orelse {
                    et.destroy();
                    for (buf[0..count]) |xt| ty.wasm_exporttype_delete(xt);
                    alloc().free(buf);
                    return;
                };
                buf[count] = @ptrCast(obj);
                count += 1;
            }
            dst.* = .{ .size = count, .data = buf.ptr };
        }
    }
}

pub export fn wasm_module_serialize(
    mod_ptr: ?*const c.WasmModule,
    out: ?*c.WasmByteVec,
) callconv(.c) void {
    const dst = out orelse return;
    dst.* = .{};
    const mod = ModuleObj.fromCConst(mod_ptr) orelse return;
    const src = if (mod.compiled_cwasm.len > 0) mod.compiled_cwasm else mod.raw_bytes;
    dst.* = ty.cloneBytesToVec(src) orelse .{};
}

pub export fn wasm_module_deserialize(
    store_ptr: ?*c.WasmStore,
    binary: ?*const c.WasmByteVec,
) callconv(.c) ?*c.WasmModule {
    const store = engine.StoreObj.fromC(store_ptr) orelse return null;
    const vec = binary orelse return null;
    const bytes = vec.slice();
    const obj = if (isAotBinary(bytes))
        ModuleObj.loadPrecompiledForStore(store, bytes)
    else
        ModuleObj.loadWasmForStore(store, bytes);
    return (obj orelse return null).asC();
}

pub export fn wasm_module_share(mod_ptr: ?*const c.WasmModule) callconv(.c) ?*c.WasmSharedModule {
    const mod: *ModuleObj = @constCast(ModuleObj.fromCConst(mod_ptr) orelse return null);
    return @ptrCast(SharedModuleObj.create(mod) orelse return null);
}

pub export fn wasm_module_obtain(
    store_ptr: ?*c.WasmStore,
    shared_ptr: ?*const c.WasmSharedModule,
) callconv(.c) ?*c.WasmModule {
    const store = engine.StoreObj.fromC(store_ptr) orelse return null;
    const shared = SharedModuleObj.fromCConst(shared_ptr) orelse return null;
    if (!isBackendAllowedForStore(store, shared.module.backend)) return null;
    shared.module.header.retain();
    return shared.module.asC();
}

pub export fn wasm_shared_module_delete(shared_ptr: ?*c.WasmSharedModule) callconv(.c) void {
    const shared = SharedModuleObj.fromC(shared_ptr) orelse return;
    shared.destroy();
}
